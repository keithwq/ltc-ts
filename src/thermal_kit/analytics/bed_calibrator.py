"""Pure-NumPy automatic oblique-bed calibration engine for MI1602 + K-6011-M debugging."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from ..protocol import HEIGHT, WIDTH, ThermalFrame
from ..radar_client import BR_VALID_MAX, BR_VALID_MIN, HR_VALID_MAX, HR_VALID_MIN
from ..recorder import OfflineDataset
from .config import VALID_BED_ROI_SOURCES, AnalyticsConfig, BedROI
from .detector import (
    ThermalHumanDetector,
    binary_dilate_3x3,
    binary_erode_3x3,
    connected_components_rle,
    max_filter_2d,
)
from .tracker import MultiPersonTracker

TOTAL_PIXELS = float(WIDTH * HEIGHT)
MIN_BED_AREA_PCT = 5.0
MAX_BED_AREA_PCT = 90.0
C2_MIN_AREA_PCT = 8.0
C2_MAX_AREA_PCT = 85.0
MAX_SOLO_SPEED_PX_S = 10.0
ORTHOGONAL_SNAP_DEG = 7.0
WARM_IMPRINT_MAX_AGE_S = 90.0


def _to_valid_num(val: Any, lo: float, hi: float) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if num != num or not (lo <= num <= hi):
        return None
    return num


def _track_float(tr: Any, name: str, default: float = 0.0) -> float:
    if isinstance(tr, dict):
        val = tr.get(name, default)
    else:
        val = getattr(tr, name, default)
    if val is None or isinstance(val, bool):
        return float(default)
    try:
        num = float(val)
    except (TypeError, ValueError):
        return float(default)
    return float(default) if num != num else num


def _track_bbox(tr: Any) -> tuple[int, int, int, int] | None:
    if isinstance(tr, dict):
        bbox = tr.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            return int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        if all(k in tr for k in ("x0", "y0", "x1", "y1")):
            return int(tr["x0"]), int(tr["y0"]), int(tr["x1"]), int(tr["y1"])
        return None
    if all(hasattr(tr, k) for k in ("x0", "y0", "x1", "y1")):
        return int(tr.x0), int(tr.y0), int(tr.x1), int(tr.y1)
    return None


def _order_quad_clockwise(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Order 4 vertices clockwise starting from top-left (TL, TR, BR, BL)."""
    cx = sum(p[0] for p in points) / float(len(points))
    cy = sum(p[1] for p in points) / float(len(points))
    ordered = sorted(points, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    tl_idx = min(range(len(ordered)), key=lambda i: (ordered[i][0] + ordered[i][1], ordered[i][1], ordered[i][0]))
    return ordered[tl_idx:] + ordered[:tl_idx]


@dataclass
class BedCalibrationResult:
    """Result returned by automatic bed fitting."""

    ok: bool
    status: str  # "READY" | "COLLECTING" | "INSUFFICIENT_DATA" | "INVALID_GEOMETRY"
    bed_roi: BedROI | None
    confidence: float
    bed_area_pct: float
    angle_deg: float
    radar_verified: bool
    eligible_frames: int
    total_frames: int
    rejected_multi_frames: int
    rejected_motion_frames: int
    rejected_radar_off_bed_frames: int
    ambiguous_clusters: bool
    warnings: list[str] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "status": self.status,
            "bed_roi": self.bed_roi.to_dict() if self.bed_roi is not None else None,
            "confidence": round(float(self.confidence), 3),
            "bed_area_pct": round(float(self.bed_area_pct), 1),
            "angle_deg": round(float(self.angle_deg), 1),
            "radar_verified": bool(self.radar_verified),
            "eligible_frames": int(self.eligible_frames),
            "total_frames": int(self.total_frames),
            "rejected_multi_frames": int(self.rejected_multi_frames),
            "rejected_motion_frames": int(self.rejected_motion_frames),
            "rejected_radar_off_bed_frames": int(self.rejected_radar_off_bed_frames),
            "ambiguous_clusters": bool(self.ambiguous_clusters),
            "warnings": list(self.warnings),
            "summary": self.summary,
        }


class AutoBedAccumulator:
    """Stateful pure-NumPy accumulator that fits a 4-point BedROI from solo lying footprints."""

    def __init__(
        self,
        *,
        mount_mode: str = "side_angled",
        source: str = "auto_live",
        min_eligible_frames: int = 12,
        preview_min_frames: int = 6,
        radar_range_verified: bool = False,
    ) -> None:
        self.mount_mode = mount_mode if mount_mode in ("side_angled", "top_down") else "side_angled"
        self.source = source if source in VALID_BED_ROI_SOURCES else "auto_live"
        self.min_eligible_frames = max(2, int(min_eligible_frames))
        self.preview_min_frames = max(2, min(self.min_eligible_frames, int(preview_min_frames)))
        self.radar_range_verified = bool(radar_range_verified)
        self.reset()

    def reset(self) -> None:
        self.radar_occ_weight = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
        self.thermal_occ_weight = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
        self.warm_imprint = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
        self.active_history_mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
        self._recent_lying_zone: np.ndarray | None = None
        self._prev_empty_t: np.ndarray | None = None

        self.total_frames = 0
        self.eligible_frames = 0
        self.radar_verified_frames = 0
        self.rejected_multi_frames = 0
        self.rejected_motion_frames = 0
        self.rejected_radar_off_bed_frames = 0
        self._session_radar_confirmed = False
        self._saw_fresh_radar_off_bed = False
        self._last_occupied_elapsed_s: float | None = None
        self._elapsed_s = 0.0

    def observe(
        self,
        t_med: np.ndarray,
        human_mask: np.ndarray,
        tracks: Sequence[Any],
        person_count: int,
        ambient_c: float,
        *,
        radar_snap: dict[str, Any] | None = None,
        camera_handling_rejected: bool = False,
        dt_s: float = 0.1,
        ml_bed_prob: np.ndarray | None = None,
    ) -> None:
        self.total_frames += 1
        dt = float(max(0.01, min(5.0, dt_s)))
        self._elapsed_s += dt

        if camera_handling_rejected:
            self._prev_empty_t = None
            return

        if person_count >= 2:
            self.rejected_multi_frames += 1
            self._prev_empty_t = None
            return

        if person_count == 0:
            if (
                self._last_occupied_elapsed_s is not None
                and (self._elapsed_s - self._last_occupied_elapsed_s) <= WARM_IMPRINT_MAX_AGE_S
                and self.active_history_mask.any()
            ):
                if self._recent_lying_zone is None:
                    self._recent_lying_zone = max_filter_2d(
                        self.active_history_mask.astype(np.float32), radius=12
                    ) > 0.5
                warm = (
                    self._recent_lying_zone
                    & (t_med >= float(ambient_c) + 2.0)
                    & (t_med <= float(ambient_c) + 10.0)
                )
                if self._prev_empty_t is not None:
                    warm &= np.abs(t_med - self._prev_empty_t) < 0.85
                if warm.any():
                    self.warm_imprint += 0.35 * warm.astype(np.float32)
                if ml_bed_prob is not None:
                    ml_bed = (ml_bed_prob >= 0.45) & self._recent_lying_zone
                    if ml_bed.any():
                        self.warm_imprint += 0.25 * ml_bed.astype(np.float32)
            self._prev_empty_t = t_med
            return

        self._prev_empty_t = None
        mask_bool = np.asarray(human_mask, dtype=bool)
        if not mask_bool.any():
            return

        # Dual-track K6 radar inspection
        radar_fresh = bool(radar_snap and radar_snap.get("available") and radar_snap.get("fresh"))
        radar_is_bed = (radar_snap.get("is_bed") is True) if radar_fresh and radar_snap else False
        radar_off_bed = (radar_snap.get("is_bed") is False) if radar_fresh and radar_snap else False
        hr_val = _to_valid_num(radar_snap.get("hr"), HR_VALID_MIN, HR_VALID_MAX) if (radar_fresh and radar_snap) else None
        br_val = _to_valid_num(radar_snap.get("br"), BR_VALID_MIN, BR_VALID_MAX) if (radar_fresh and radar_snap) else None
        radar_vitals_ok = bool(radar_is_bed and hr_val is not None and br_val is not None)

        if radar_off_bed:
            if self.radar_range_verified or self._session_radar_confirmed:
                self.rejected_radar_off_bed_frames += 1
                return
            self._saw_fresh_radar_off_bed = True

        # Solo motion & posture gate
        if tracks:
            tr0 = tracks[0]
            speed = _track_float(tr0, "speed_px_s", 0.0)
            aspect = _track_float(tr0, "aspect_ratio", 1.0)
            orient = _track_float(tr0, "orientation_deg", 45.0)
        else:
            ys_m, xs_m = np.where(mask_bool)
            bw = int(xs_m.max() - xs_m.min() + 1)
            bh = int(ys_m.max() - ys_m.min() + 1)
            speed = 0.0
            aspect = bw / float(max(1, bh))
            orient = 80.0 if aspect >= 1.1 else 20.0

        if speed > MAX_SOLO_SPEED_PX_S:
            self.rejected_motion_frames += 1
            return

        if self.mount_mode == "side_angled" and not radar_vitals_ok:
            if aspect < 0.62 and orient < 28.0 and speed > 3.5:
                self.rejected_motion_frames += 1
                return

        self.eligible_frames += 1
        mask_f = mask_bool.astype(np.float32)

        if radar_vitals_ok:
            self._session_radar_confirmed = True
            self.radar_verified_frames += 1
            self.radar_occ_weight += 2.0 * mask_f
            self.thermal_occ_weight += 2.0 * mask_f
        else:
            is_lying_pose = (self.mount_mode == "top_down") or (orient >= 40.0) or (aspect >= 0.95)
            w = 1.2 if is_lying_pose else 0.8
            blob_area = int(mask_bool.sum())
            # Merged patient+caregiver blobs often exceed ~2100 px when heads fail to split;
            # keep a low weight rather than dropping completely so close-up cameras still work.
            if blob_area > 2100:
                w *= 0.35
            self.thermal_occ_weight += w * mask_f

        self.active_history_mask |= mask_bool
        self._last_occupied_elapsed_s = self._elapsed_s
        self._recent_lying_zone = None

    def solve(self, *, allow_preview: bool = False) -> BedCalibrationResult:
        req = self.preview_min_frames if allow_preview else self.min_eligible_frames
        if self.eligible_frames < req:
            status = "COLLECTING" if allow_preview else "INSUFFICIENT_DATA"
            summary = (
                f"正在采集单人卧姿热轮廓（{self.eligible_frames}/{req} 帧）…"
                if allow_preview
                else f"有效单人卧床帧不足（{self.eligible_frames}/{req} 帧），请保持单人静卧后重试。"
            )
            return BedCalibrationResult(
                ok=False,
                status=status,
                bed_roi=None,
                confidence=0.0,
                bed_area_pct=0.0,
                angle_deg=0.0,
                radar_verified=False,
                eligible_frames=self.eligible_frames,
                total_frames=self.total_frames,
                rejected_multi_frames=self.rejected_multi_frames,
                rejected_motion_frames=self.rejected_motion_frames,
                rejected_radar_off_bed_frames=self.rejected_radar_off_bed_frames,
                ambiguous_clusters=False,
                warnings=[],
                summary=summary,
            )

        use_radar_track = self.radar_verified_frames >= req
        occ = self.radar_occ_weight if use_radar_track else self.thermal_occ_weight
        occ_max = float(occ.max())
        if occ_max <= 1e-6:
            return BedCalibrationResult(
                ok=False,
                status="INSUFFICIENT_DATA",
                bed_roi=None,
                confidence=0.0,
                bed_area_pct=0.0,
                angle_deg=0.0,
                radar_verified=False,
                eligible_frames=self.eligible_frames,
                total_frames=self.total_frames,
                rejected_multi_frames=self.rejected_multi_frames,
                rejected_motion_frames=self.rejected_motion_frames,
                rejected_radar_off_bed_frames=self.rejected_radar_off_bed_frames,
                ambiguous_clusters=False,
                warnings=[],
                summary="未累积到有效卧床热图。",
            )

        score = occ / occ_max
        warm_max = float(self.warm_imprint.max())
        if warm_max > 1e-6:
            score = score + 0.38 * (self.warm_imprint / warm_max)

        active = binary_erode_3x3(binary_dilate_3x3(score >= 0.22))
        labels, n_comp = connected_components_rle(active)
        if n_comp == 0:
            return BedCalibrationResult(
                ok=False,
                status="INSUFFICIENT_DATA",
                bed_roi=None,
                confidence=0.0,
                bed_area_pct=0.0,
                angle_deg=0.0,
                radar_verified=use_radar_track,
                eligible_frames=self.eligible_frames,
                total_frames=self.total_frames,
                rejected_multi_frames=self.rejected_multi_frames,
                rejected_motion_frames=self.rejected_motion_frames,
                rejected_radar_off_bed_frames=self.rejected_radar_off_bed_frames,
                ambiguous_clusters=False,
                warnings=[],
                summary="有效前景过弱，未能提取卧姿连通区域。",
            )

        comps: list[tuple[float, float, float, np.ndarray, np.ndarray]] = []
        total_comp_weight = 0.0
        for cid in range(1, n_comp + 1):
            ys_c, xs_c = np.where(labels == cid)
            if len(xs_c) < 8:
                continue
            w_c = score[ys_c, xs_c]
            w_sum_c = float(w_c.sum())
            if w_sum_c <= 1e-6:
                continue
            cx_c = float(np.dot(xs_c, w_c) / w_sum_c)
            cy_c = float(np.dot(ys_c, w_c) / w_sum_c)
            total_comp_weight += w_sum_c
            comps.append((w_sum_c, cx_c, cy_c, ys_c, xs_c))

        if not comps:
            return BedCalibrationResult(
                ok=False,
                status="INSUFFICIENT_DATA",
                bed_roi=None,
                confidence=0.0,
                bed_area_pct=0.0,
                angle_deg=0.0,
                radar_verified=use_radar_track,
                eligible_frames=self.eligible_frames,
                total_frames=self.total_frames,
                rejected_multi_frames=self.rejected_multi_frames,
                rejected_motion_frames=self.rejected_motion_frames,
                rejected_radar_off_bed_frames=self.rejected_radar_off_bed_frames,
                ambiguous_clusters=False,
                warnings=[],
                summary="有效卧姿区域面积过小。",
            )

        comps.sort(key=lambda item: item[0], reverse=True)
        w1, cx1, cy1, ys1, xs1 = comps[0]

        ambiguous_clusters = False
        for w2, cx2, cy2, _ys2, _xs2 in comps[1:]:
            if w2 >= 0.25 * w1 and math.hypot(cx2 - cx1, cy2 - cy1) >= 25.0:
                ambiguous_clusters = True
                break

        # Weighted PCA OBB on dominant cluster
        weights1 = score[ys1, xs1].astype(np.float64)
        w_sum = float(weights1.sum())
        mx = float(np.dot(xs1, weights1) / w_sum)
        my = float(np.dot(ys1, weights1) / w_sum)
        dx = xs1.astype(np.float64) - mx
        dy = ys1.astype(np.float64) - my
        cxx = float(np.dot(dx * dx, weights1) / w_sum)
        cyy = float(np.dot(dy * dy, weights1) / w_sum)
        cxy = float(np.dot(dx * dy, weights1) / w_sum)

        theta = 0.5 * math.atan2(2.0 * cxy, cxx - cyy)
        ux, uy = math.cos(theta), math.sin(theta)
        if ux < 0.0 or (abs(ux) < 1e-9 and uy < 0.0):
            ux, uy = -ux, -uy
        raw_angle_deg = math.degrees(math.atan2(uy, ux))

        if abs(raw_angle_deg) <= ORTHOGONAL_SNAP_DEG:
            angle_deg = 0.0
            ux, uy = 1.0, 0.0
            vx, vy = 0.0, 1.0
        elif abs(abs(raw_angle_deg) - 90.0) <= ORTHOGONAL_SNAP_DEG:
            angle_deg = 90.0
            ux, uy = 0.0, 1.0
            vx, vy = -1.0, 0.0
        else:
            angle_deg = raw_angle_deg
            vx, vy = -uy, ux

        proj_u = dx * ux + dy * uy
        proj_v = dx * vx + dy * vy
        comp_area = float(len(xs1))
        pct_lo, pct_hi = (5.0, 95.0) if comp_area >= 2200.0 else (2.0, 98.0)
        u_min, u_max = (float(p) for p in np.percentile(proj_u, [pct_lo, pct_hi]))
        v_min, v_max = (float(p) for p in np.percentile(proj_v, [pct_lo, pct_hi]))
        span_u = max(4.0, u_max - u_min)
        span_v = max(4.0, v_max - v_min)
        if span_v > span_u:
            ux, uy, vx, vy = vx, vy, -ux, -uy
            u_min, u_max, v_min, v_max = v_min, v_max, -u_max, -u_min
            span_u, span_v = span_v, span_u
            if ux < 0.0 or (abs(ux) < 1e-9 and uy < 0.0):
                ux, uy = -ux, -uy
            angle_deg = math.degrees(math.atan2(uy, ux))
            if abs(angle_deg) <= ORTHOGONAL_SNAP_DEG:
                angle_deg = 0.0
            elif abs(abs(angle_deg) - 90.0) <= ORTHOGONAL_SNAP_DEG:
                angle_deg = 90.0

        # Once a large occupancy union already traces the mattress (>= ~2000 px), taper expansion
        # so multi-pose real clips don't balloon onto the surrounding floor.
        margin_scale = min(1.0, max(0.30, 2000.0 / max(1.0, comp_area)))
        pad_u = float(np.clip(0.18 * span_u, 4.0, 14.0)) * margin_scale
        if span_v < 0.55 * span_u:
            pad_v = float(np.clip(0.32 * span_v, 6.0, 18.0)) * margin_scale
        else:
            pad_v = float(np.clip(0.18 * span_v, 4.0, 12.0)) * margin_scale

        eu0, eu1 = u_min - pad_u, u_max + pad_u
        ev0, ev1 = v_min - pad_v, v_max + pad_v

        raw_corners = [
            (
                max(0, min(WIDTH - 1, int(round(mx + eu * ux + ev * vx)))),
                max(0, min(HEIGHT - 1, int(round(my + eu * uy + ev * vy)))),
            )
            for eu, ev in ((eu0, ev0), (eu1, ev0), (eu1, ev1), (eu0, ev1))
        ]
        corners = _order_quad_clockwise(raw_corners)
        xs_b = [p[0] for p in corners]
        ys_b = [p[1] for p in corners]
        roi = BedROI(min(xs_b), min(ys_b), max(xs_b), max(ys_b), polygon=corners, source=self.source).normalized()
        bed_area_px = roi.area
        bed_area_pct = round(100.0 * float(bed_area_px) / TOTAL_PIXELS, 1)

        warnings: list[str] = []
        if bed_area_px < 16 or bed_area_pct < MIN_BED_AREA_PCT or bed_area_pct > MAX_BED_AREA_PCT:
            if bed_area_pct < MIN_BED_AREA_PCT:
                warnings.append(
                    f"拟合床区占画幅仅 {bed_area_pct:.1f}%（<5%），机位过远或俯角过平，请按规范调整机位后重试。"
                )
            else:
                warnings.append(
                    f"拟合床区占画幅 {bed_area_pct:.1f}%（>90%），机位过近或俯角过陡，请核对安装高度与视场。"
                )
            return BedCalibrationResult(
                ok=False,
                status="INVALID_GEOMETRY",
                bed_roi=None,
                confidence=0.0,
                bed_area_pct=bed_area_pct,
                angle_deg=round(angle_deg, 1),
                radar_verified=use_radar_track,
                eligible_frames=self.eligible_frames,
                total_frames=self.total_frames,
                rejected_multi_frames=self.rejected_multi_frames,
                rejected_motion_frames=self.rejected_motion_frames,
                rejected_radar_off_bed_frames=self.rejected_radar_off_bed_frames,
                ambiguous_clusters=ambiguous_clusters,
                warnings=warnings,
                summary=warnings[0],
            )

        if bed_area_pct < C2_MIN_AREA_PCT:
            warnings.append(f"床区占比 {bed_area_pct:.1f}% 偏小（建议 8%~85%），请核对 K6 1.5m 探测包络。")
        elif bed_area_pct > C2_MAX_AREA_PCT:
            warnings.append(f"床区占比 {bed_area_pct:.1f}% 偏大（建议 8%~85%），床沿跌倒视野可能受限。")

        sample_score = min(1.0, self.eligible_frames / float(max(12, self.min_eligible_frames * 2)))
        cluster_conc = w1 / max(1e-6, total_comp_weight)
        geom_score = 1.0 if (C2_MIN_AREA_PCT <= bed_area_pct <= C2_MAX_AREA_PCT) else 0.55
        radar_bonus = 1.0 if use_radar_track else 0.0
        conf = 0.35 * sample_score + 0.25 * cluster_conc + 0.25 * geom_score + 0.15 * radar_bonus

        if not use_radar_track:
            conf = min(conf, 0.85)
        if self._saw_fresh_radar_off_bed and not self._session_radar_confirmed and not self.radar_range_verified:
            conf = min(conf, 0.72)
            warnings.append("K6 雷达全程未检出在床体征，已按纯热像静卧轮廓估算床区；请核查雷达距离 ≤1.5m 与朝向。")
        if ambiguous_clusters:
            conf = min(conf, 0.60)
            warnings.append("画面存在多个长时间低姿/卧姿热区（可能含地面跌倒或沙发休息），请务必人工核对候选床框。")

        conf = round(float(np.clip(conf, 0.05, 0.99)), 3)
        mode_txt = "双模雷达佐证" if use_radar_track else "热像静卧轮廓"
        summary = f"已自动拟合斜床（{mode_txt}，占比 {bed_area_pct:.1f}%，倾角 {angle_deg:.1f}°）。"
        return BedCalibrationResult(
            ok=True,
            status="READY",
            bed_roi=roi,
            confidence=conf,
            bed_area_pct=bed_area_pct,
            angle_deg=round(angle_deg, 1),
            radar_verified=use_radar_track,
            eligible_frames=self.eligible_frames,
            total_frames=self.total_frames,
            rejected_multi_frames=self.rejected_multi_frames,
            rejected_motion_frames=self.rejected_motion_frames,
            rejected_radar_off_bed_frames=self.rejected_radar_off_bed_frames,
            ambiguous_clusters=ambiguous_clusters,
            warnings=warnings,
            summary=summary,
        )


class LiveBedCalibrationSession:
    """Thread-safe 15s live thermal (+ optional K6 radar) auto-bed capture session."""

    def __init__(self, device_id: str = "ASH01202") -> None:
        self._lock = threading.Lock()
        self.reset(device_id)

    def reset(self, device_id: str | None = None) -> None:
        with self._lock:
            self._device_id = (device_id or getattr(self, "_device_id", "ASH01202")).strip() or "ASH01202"
            self._state = "IDLE"  # IDLE | RUNNING | DONE | STOPPED
            self._duration_s = 15.0
            self._mount_mode = "side_angled"
            self._use_radar = True
            self._radar_range_verified = False
            self._started_mono: float | None = None
            self._finished_mono: float | None = None
            self._acc: AutoBedAccumulator | None = None
            self._last_result: BedCalibrationResult | None = None

    def is_running(self) -> bool:
        with self._lock:
            return self._state == "RUNNING"

    def start(
        self,
        device_id: str,
        *,
        duration_s: float = 15.0,
        mount_mode: str = "side_angled",
        use_radar: bool = True,
        radar_range_verified: bool = False,
        prefill_samples: Sequence[dict[str, Any]] | None = None,
        now_mono: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            clean_dev = (device_id or "").strip() or self._device_id
            dur = max(5.0, min(60.0, float(duration_s)))
            t_m = time.monotonic() if now_mono is None else float(now_mono)

            self._device_id = clean_dev
            self._state = "RUNNING"
            self._duration_s = dur
            self._mount_mode = mount_mode if mount_mode in ("side_angled", "top_down") else "side_angled"
            self._use_radar = bool(use_radar)
            self._radar_range_verified = bool(radar_range_verified)
            self._started_mono = t_m
            self._finished_mono = None

            self._acc = AutoBedAccumulator(
                mount_mode=self._mount_mode,
                source="auto_live",
                min_eligible_frames=8,
                preview_min_frames=5,
                radar_range_verified=self._radar_range_verified,
            )
            if prefill_samples:
                for smp in prefill_samples:
                    t_med = smp.get("t_med")
                    human_mask = smp.get("human_mask")
                    if t_med is None or human_mask is None:
                        continue
                    self._acc.observe(
                        t_med,
                        human_mask,
                        smp.get("tracks") or [],
                        int(smp.get("person_count") or 0),
                        float(smp.get("ambient_c") or 20.0),
                        radar_snap=(smp.get("radar_snap") if self._use_radar else None),
                        camera_handling_rejected=bool(smp.get("camera_handling_rejected", False)),
                        dt_s=float(smp.get("dt_s") or 0.1),
                        ml_bed_prob=smp.get("ml_bed_prob"),
                    )
            self._last_result = self._acc.solve(allow_preview=True)
            return self._build_status_locked(t_m)

    def observe(
        self,
        *,
        device_id: str | None = None,
        t_med: np.ndarray | None = None,
        human_mask: np.ndarray | None = None,
        tracks: Sequence[Any] = (),
        person_count: int = 0,
        ambient_c: float = 20.0,
        radar_snap: dict[str, Any] | None = None,
        camera_handling_rejected: bool = False,
        dt_s: float = 0.1,
        now_mono: float | None = None,
        ml_bed_prob: np.ndarray | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            t_m = time.monotonic() if now_mono is None else float(now_mono)
            if self._state != "RUNNING" or self._acc is None:
                return self._build_status_locked(t_m)
            if device_id and device_id.strip() != self._device_id:
                return self._build_status_locked(t_m)

            if t_med is not None and human_mask is not None:
                self._acc.observe(
                    t_med,
                    human_mask,
                    tracks,
                    person_count,
                    ambient_c,
                    radar_snap=(radar_snap if self._use_radar else None),
                    camera_handling_rejected=camera_handling_rejected,
                    dt_s=dt_s,
                    ml_bed_prob=ml_bed_prob,
                )

            if self._started_mono is not None and (t_m - self._started_mono) >= self._duration_s:
                self._last_result = self._acc.solve(allow_preview=False)
                self._state = "DONE"
                self._finished_mono = t_m
            else:
                self._last_result = self._acc.solve(allow_preview=True)
            return self._build_status_locked(t_m)

    def stop(self, *, now_mono: float | None = None) -> dict[str, Any]:
        with self._lock:
            t_m = time.monotonic() if now_mono is None else float(now_mono)
            if self._state == "RUNNING":
                if self._acc is not None:
                    self._last_result = self._acc.solve(allow_preview=False)
                self._finished_mono = t_m
                self._state = "STOPPED"
            return self._build_status_locked(t_m)

    def status(self, *, now_mono: float | None = None) -> dict[str, Any]:
        with self._lock:
            t_m = time.monotonic() if now_mono is None else float(now_mono)
            if self._state == "RUNNING" and self._started_mono is not None and (t_m - self._started_mono) >= self._duration_s:
                if self._acc is not None:
                    self._last_result = self._acc.solve(allow_preview=False)
                self._state = "DONE"
                self._finished_mono = t_m
            return self._build_status_locked(t_m)

    def _build_status_locked(self, now_m: float) -> dict[str, Any]:
        if self._started_mono is None:
            elapsed = 0.0
        elif self._finished_mono is not None:
            elapsed = max(0.0, min(self._duration_s, self._finished_mono - self._started_mono))
        else:
            elapsed = max(0.0, min(self._duration_s, now_m - self._started_mono))
        remaining = max(0.0, self._duration_s - elapsed) if self._state == "RUNNING" else 0.0
        progress_pct = (
            round(100.0 * elapsed / self._duration_s, 1)
            if (self._started_mono is not None and self._duration_s > 0)
            else 0.0
        )
        return {
            "device_id": self._device_id,
            "state": self._state,
            "active": self._state == "RUNNING",
            "duration_s": round(self._duration_s, 1),
            "elapsed_s": round(elapsed, 1),
            "remaining_s": round(remaining, 1),
            "progress_pct": progress_pct,
            "use_radar": self._use_radar,
            "result": self._last_result.to_dict() if self._last_result is not None else None,
        }


def _select_sample_indices(total: int, max_samples: int) -> list[int]:
    if total <= 0:
        return []
    cap = max(8, int(max_samples))
    if total <= cap:
        return list(range(total))
    if total <= cap * 3:
        step = max(2, int(math.ceil(total / float(cap))))
        return list(range(0, total, step))[:cap]
    # Long recordings: evenly spaced contiguous 8-frame micro-bursts keep tracker lock intact
    win_len = 8
    n_wins = max(1, cap // win_len)
    indices: list[int] = []
    seen: set[int] = set()
    max_start = max(0, total - win_len)
    for w in range(n_wins):
        start = int(round(w * max_start / float(max(1, n_wins - 1)))) if n_wins > 1 else 0
        for off in range(win_len):
            idx = start + off
            if idx < total and idx not in seen:
                seen.add(idx)
                indices.append(idx)
    indices.sort()
    return indices


def _scan_indexed_frames(
    total: int,
    get_frame_fn: Callable[[int], ThermalFrame],
    config: AnalyticsConfig,
    *,
    max_samples: int = 200,
    source: str = "auto_replay",
) -> BedCalibrationResult:
    if total <= 0:
        return BedCalibrationResult(
            ok=False,
            status="INSUFFICIENT_DATA",
            bed_roi=None,
            confidence=0.0,
            bed_area_pct=0.0,
            angle_deg=0.0,
            radar_verified=False,
            eligible_frames=0,
            total_frames=0,
            rejected_multi_frames=0,
            rejected_motion_frames=0,
            rejected_radar_off_bed_frames=0,
            ambiguous_clusters=False,
            warnings=[],
            summary="数据集为空，无法自动识别床位。",
        )

    scan_cfg = config.updated({"bed_roi": None, "enabled": True})
    detector = ThermalHumanDetector(scan_cfg)
    tracker = MultiPersonTracker(scan_cfg)
    min_req = 4 if total < 12 else 6
    acc = AutoBedAccumulator(
        mount_mode=scan_cfg.mount_mode,
        source=source,
        min_eligible_frames=min_req,
        preview_min_frames=min(4, min_req),
    )
    fallback_acc = AutoBedAccumulator(
        mount_mode=scan_cfg.mount_mode,
        source=source,
        min_eligible_frames=min_req,
        preview_min_frames=min(4, min_req),
    )

    indices = _select_sample_indices(total, max_samples)
    prev_idx: int | None = None
    prev_ts_ms: int | None = None

    for idx in indices:
        fr = get_frame_fn(idx)
        ts_ms = int(fr.header.timestamp_ms)
        idx_jump = (idx - prev_idx) if prev_idx is not None else 1
        if prev_ts_ms is not None and 20 <= (ts_ms - prev_ts_ms) <= 5000 and idx_jump <= 4:
            dt_s = (ts_ms - prev_ts_ms) / 1000.0
        elif idx_jump > 4:
            dt_s = 2.0
        else:
            dt_s = float(np.clip(0.1 * max(1, idx_jump), 0.05, 0.5))
        prev_idx = idx
        prev_ts_ms = ts_ms

        t_c = fr.temp_c
        dets = detector.detect(t_c, dt_s=dt_s)
        tracks = tracker.update(dets, dt_s=dt_s)
        t_med = detector.last_t_med if detector.last_t_med is not None else t_c
        h_mask = (
            detector.last_confirmed_human_mask
            if detector.last_confirmed_human_mask is not None
            else np.zeros((HEIGHT, WIDTH), dtype=bool)
        )
        amb_c = detector.last_ambient_c

        acc.observe(
            t_med,
            h_mask,
            tracks,
            len(tracks),
            amb_c,
            camera_handling_rejected=detector.last_camera_handling,
            dt_s=dt_s,
        )

        # Single-pass multi-person fallback candidate: isolate the slowest/stillest lying track
        if len(tracks) >= 2 and not detector.last_camera_handling and h_mask.any():
            best_tr = min(
                tracks,
                key=lambda tr: (
                    tr.speed_px_s,
                    0 if (tr.orientation_deg >= 40.0 or tr.aspect_ratio >= 0.95) else 1,
                    -tr.area,
                ),
            )
            if best_tr.speed_px_s <= 6.5:
                sub_mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
                x0, y0 = max(0, best_tr.x0), max(0, best_tr.y0)
                x1, y1 = min(WIDTH - 1, best_tr.x1), min(HEIGHT - 1, best_tr.y1)
                if x1 >= x0 and y1 >= y0:
                    sub_mask[y0 : y1 + 1, x0 : x1 + 1] = h_mask[y0 : y1 + 1, x0 : x1 + 1]
                if sub_mask.any():
                    fallback_acc.observe(
                        t_med,
                        sub_mask,
                        [best_tr],
                        1,
                        amb_c,
                        camera_handling_rejected=False,
                        dt_s=dt_s,
                    )

    res = acc.solve(allow_preview=False)
    if res.ok:
        return res

    if acc.eligible_frames < min_req and acc.rejected_multi_frames >= 10:
        fb_res = fallback_acc.solve(allow_preview=False)
        if fb_res.ok:
            fb_res.confidence = round(min(fb_res.confidence, 0.65), 3)
            fb_res.warnings = ["录像含持续多人，已优先按静卧目标估算，请核对四点边界。", *fb_res.warnings]
            fb_res.summary = f"已从多人录像中估算斜床（占比 {fb_res.bed_area_pct:.1f}%），请微调核对。"
            return fb_res

    return res


def auto_detect_bed_from_frames(
    frames: Sequence[ThermalFrame],
    config: AnalyticsConfig,
    *,
    max_samples: int = 200,
    source: str = "auto_replay",
) -> BedCalibrationResult:
    """Fit a 4-point BedROI automatically from an in-memory sequence of ThermalFrame."""
    return _scan_indexed_frames(
        len(frames),
        lambda idx: frames[idx],
        config,
        max_samples=max_samples,
        source=source,
    )


def auto_detect_bed_from_dataset(
    dataset: OfflineDataset,
    config: AnalyticsConfig,
    *,
    max_samples: int = 200,
    source: str = "auto_replay",
) -> BedCalibrationResult:
    """Fit a 4-point BedROI automatically by sampling frames from an OfflineDataset."""
    return _scan_indexed_frames(
        dataset.frame_count,
        lambda idx: dataset.get_frame(idx, verify_crc=False),
        config,
        max_samples=max_samples,
        source=source,
    )
