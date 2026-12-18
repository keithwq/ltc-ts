"""Unified real-time & batch offline analytics pipeline for MI1602 thermal frames."""

from __future__ import annotations

import hashlib
import logging
import time
from collections import deque
from typing import Any

_LOGGER = logging.getLogger(__name__)

import numpy as np

from ..protocol import ThermalFrame
from ..recorder import OfflineDataset, format_hhmmss
from .behavior import (
    AnalyticsEvent,
    BedOccupancyEngine,
    FallDetector,
    LtcTriFraudEngine,
    assign_roles,
    classify_posture,
    update_track_posture,
)
from .config import AnalyticsConfig
from .detector import ThermalHumanDetector
from .fusion import DualModalFusionEngine
from .ml_action import MlActionClassifier
from .ml_detector import MlThermalDetector
from .ml_runtime import is_ml_available
from .person_matte import PersonMatteExtractor, PersonMatteResult
from .tracker import MultiPersonTracker


class ThermalAnalyticsPipeline:
    """Stateful per-stream / per-replay business analytics pipeline.

    Processes each 160x120 MI1602 ThermalFrame through:
      1. Physics-aware thermal human detection & multi-person head-peak splitting
      2. Pure-NumPy Hungarian multi-object tracking (dt-aware kinematics)
      3. Posture & LTC role classification (PATIENT / CAREGIVER / ASSESSOR)
      4. Debounced Bed Occupancy State Machine (在离床)
      5. Multi-Cue Temporal Fall Detection (跌倒识别, Bed-ROI excluded)
      6. 长护险“三假”反欺诈审计引擎 (反假失能 · 反假评估 · 反假服务)
    """

    def __init__(self, config: AnalyticsConfig | None = None) -> None:
        self.cfg = config or AnalyticsConfig()
        self._heuristic_detector = ThermalHumanDetector(self.cfg)
        self._ml_detector = MlThermalDetector(self.cfg)
        self._ml_action = MlActionClassifier(self.cfg)
        self._ml_runtime_failed: bool = False
        self.active_backend: str = self._resolve_backend(self.cfg, emit_warning=True)
        self.matte = PersonMatteExtractor(self.cfg)
        self.tracker = MultiPersonTracker(self.cfg)
        self.bed = BedOccupancyEngine(self.cfg)
        self.fall = FallDetector(self.cfg)
        self.ltc = LtcTriFraudEngine(self.cfg)
        self.fusion = DualModalFusionEngine(
            require_range_verified_for_spoof=self.cfg.radar_require_range_verified
        )

        self._events: deque[AnalyticsEvent] = deque(maxlen=150)
        self._next_event_id: int = 1
        self._last_ts_ms: int | None = None
        self._last_received_at: float | None = None
        self._frame_idx: int = 0
        self._elapsed_s: float = 0.0
        self._last_result: dict[str, Any] | None = None
        self.last_matte: PersonMatteResult | None = None

        # Hardware & anti-tamper integrity accumulators for deterministic compliance gating
        self._integrity_frames: int = 0
        self._crc_verified_frames: int = 0
        self._crc_ok_frames: int = 0
        self._vdd_anomaly_frames: int = 0
        self._tdie_anomaly_frames: int = 0
        self._occluded_frames: int = 0
        self._saturated_frames: int = 0
        self._max_gap_s: float = 0.0
        self._gap_count_gt_2s: int = 0
        self._reboots_detected: int = 0
        self._first_fc: int | None = None
        self._last_fc: int | None = None
        self._chain_hash = hashlib.sha256()

    @property
    def detector(self) -> ThermalHumanDetector | MlThermalDetector:
        return self._ml_detector if self.active_backend == "ml" else self._heuristic_detector

    def _resolve_backend(self, config: AnalyticsConfig, *, emit_warning: bool = False) -> str:
        req = getattr(config, "perception_backend", "auto")
        if req == "heuristic":
            return "heuristic"
        if self._ml_runtime_failed:
            return "heuristic"
        require_action = getattr(config, "device_profile", "fixed_dual_modal") != "portable_ir_service"
        if is_ml_available(require_action=require_action):
            return "ml"
        if emit_warning and req == "ml":
            _LOGGER.warning("perception_backend='ml' requested, but ONNX runtime or model weights are unavailable; falling back to 'heuristic'")
        return "heuristic"

    def reset(self) -> None:
        self._heuristic_detector.reset()
        self._ml_detector.reset()
        self._ml_runtime_failed = False
        self.active_backend = self._resolve_backend(self.cfg)
        self.matte.reset()
        self.tracker.reset()
        self.bed.reset()
        self.fall.reset()
        self.ltc.reset()
        self.fusion.reset()
        self._events.clear()
        self._next_event_id = 1
        self._last_ts_ms = None
        self._last_received_at = None
        self._frame_idx = 0
        self._elapsed_s = 0.0
        self._last_result = None
        self.last_matte = None
        self._integrity_frames = 0
        self._crc_verified_frames = 0
        self._crc_ok_frames = 0
        self._vdd_anomaly_frames = 0
        self._tdie_anomaly_frames = 0
        self._occluded_frames = 0
        self._saturated_frames = 0
        self._max_gap_s = 0.0
        self._gap_count_gt_2s = 0
        self._reboots_detected = 0
        self._first_fc = None
        self._last_fc = None
        self._chain_hash = hashlib.sha256()

    def integrity_summary(self) -> dict[str, Any]:
        """Return hardware integrity, anti-occlusion & stream continuity metrics for compliance gating."""
        n = max(1, self._integrity_frames)
        crc_rate = (
            (100.0 * self._crc_ok_frames / self._crc_verified_frames)
            if self._crc_verified_frames > 0
            else 0.0
        )
        eff_fps = self._integrity_frames / max(0.1, self._elapsed_s) if self._integrity_frames > 0 else 0.0
        return {
            "total_frames": self._integrity_frames,
            "elapsed_s": round(self._elapsed_s, 2),
            "effective_fps": round(eff_fps, 2),
            "crc_verified_frames": self._crc_verified_frames,
            "crc_ok_frames": self._crc_ok_frames,
            "crc_pass_rate_pct": round(crc_rate, 2),
            "vdd_anomaly_frames": self._vdd_anomaly_frames,
            "tdie_anomaly_frames": self._tdie_anomaly_frames,
            "occluded_frames": self._occluded_frames,
            "occluded_pct": round(100.0 * self._occluded_frames / n, 2),
            "saturated_frames": self._saturated_frames,
            "saturated_pct": round(100.0 * self._saturated_frames / n, 2),
            "max_gap_s": round(self._max_gap_s, 2),
            "gap_count_gt_2s": self._gap_count_gt_2s,
            "reboots_detected": self._reboots_detected,
            "first_frame_counter": self._first_fc,
            "last_frame_counter": self._last_fc,
            "stream_digest_sha256": self._chain_hash.hexdigest(),
        }

    def _record_integrity(
        self,
        frame: ThermalFrame,
        dt_s: float,
        *,
        raw_gap_s: float | None = None,
        reboot: bool = False,
    ) -> None:
        self._integrity_frames += 1
        hdr = frame.header
        if self._first_fc is None:
            self._first_fc = hdr.frame_counter
        self._last_fc = hdr.frame_counter
        eff_gap = dt_s if raw_gap_s is None else raw_gap_s
        if self._integrity_frames > 1:
            if eff_gap > self._max_gap_s:
                self._max_gap_s = eff_gap
            if eff_gap > 2.0:
                self._gap_count_gt_2s += 1
        if reboot:
            self._reboots_detected += 1
        if getattr(frame, "crc_verified", True) and frame.crc_ok is not None:
            self._crc_verified_frames += 1
            if frame.crc_ok:
                self._crc_ok_frames += 1
        if not (3.00 <= hdr.vdd_v <= 3.60):
            self._vdd_anomaly_frames += 1
        if not (-10.0 <= hdr.die_temp_c <= 70.0):
            self._tdie_anomaly_frames += 1

        # Anti-occlusion / thermal lens cover detection:
        # A covered/blocked LWIR lens produces an unnaturally flat uniform surface (p98 - p2 < 1.6C)
        # OR hot thermal saturation (> 42C across > 70% of pixels, e.g. hand pressed over lens / heater cover)
        t_sub = frame.temp_c[::4, ::4]
        span = float(np.percentile(t_sub, 98) - np.percentile(t_sub, 2))
        if span < 1.65:
            self._occluded_frames += 1
        if float((t_sub > 42.0).mean()) > 0.65:
            self._saturated_frames += 1

        # Deterministic chain hash over SPI frame header identity (CRC-protected)
        self._chain_hash.update(
            f"{hdr.frame_counter}:{hdr.timestamp_ms}:{hdr.crc_expected:04x}:{hdr.max_temp_c:.2f}:{hdr.min_temp_c:.2f}|".encode("ascii")
        )

    def update_config(self, config: AnalyticsConfig) -> None:
        prev_backend = self.active_backend
        prev_req = getattr(self.cfg, "perception_backend", "auto")
        prev_profile = getattr(self.cfg, "device_profile", "fixed_dual_modal")
        next_req = getattr(config, "perception_backend", "auto")
        next_profile = getattr(config, "device_profile", "fixed_dual_modal")
        if next_req != prev_req or next_req == "heuristic":
            self._ml_runtime_failed = False
        self.cfg = config
        self._heuristic_detector.update_config(config)
        self._ml_detector.update_config(config)
        self._ml_action.update_config(config)
        self.active_backend = self._resolve_backend(config, emit_warning=(next_req != prev_req))
        if self.active_backend != prev_backend:
            self.detector.reset()
        if next_profile != prev_profile:
            self.fall.reset()
        self.matte.update_config(config)
        self.tracker.update_config(config)
        self.bed.update_config(config)
        self.fall.update_config(config)
        self.ltc.update_config(config)
        self.fusion.require_range_verified_for_spoof = bool(config.radar_require_range_verified)

    def _compute_step_timing(self, frame: ThermalFrame, dt_override_s: float | None) -> tuple[float, float, bool]:
        """Compute clamped kinematic dt_s plus true unclipped stream gap_s and reboot flag."""
        if dt_override_s is not None:
            val = float(max(0.0, dt_override_s))
            return float(max(0.03, min(2.0, val))), val, False
        ts = frame.header.timestamp_ms
        dt = 0.2
        raw_gap_s = 0.0
        reboot = False
        if self._last_ts_ms is not None:
            diff_ms = ts - self._last_ts_ms
            if diff_ms < -1000:
                reboot = True
            elif 0 < diff_ms < 3_600_000:
                raw_gap_s = diff_ms / 1000.0
            if 20 <= diff_ms <= 5000:
                dt = diff_ms / 1000.0
            elif self._last_received_at is not None:
                wall_dt = frame.received_at - self._last_received_at
                if 0.02 <= wall_dt <= 5.0:
                    dt = wall_dt
                if raw_gap_s == 0.0 and 0.0 < wall_dt < 3600.0:
                    raw_gap_s = wall_dt
        self._last_ts_ms = ts
        self._last_received_at = frame.received_at
        return float(max(0.03, min(1.5, dt))), raw_gap_s, reboot

    def _compute_dt(self, frame: ThermalFrame, dt_override_s: float | None) -> float:
        dt_s, _raw_gap, _reboot = self._compute_step_timing(frame, dt_override_s)
        return dt_s

    def _emit_event(
        self,
        *,
        category: str,
        event_type: str,
        severity: str,
        title: str,
        detail: str,
        track_id: int | None = None,
        metrics: dict[str, Any] | None = None,
        frame_index_override: int | None = None,
    ) -> AnalyticsEvent:
        ev = AnalyticsEvent(
            event_id=self._next_event_id,
            timestamp_s=self._elapsed_s,
            frame_index=self._frame_idx if frame_index_override is None else frame_index_override,
            category=category,
            event_type=event_type,
            severity=severity,
            title=title,
            detail=detail,
            track_id=track_id,
            metrics=metrics or {},
        )
        self._next_event_id += 1
        self._events.append(ev)
        return ev

    def recent_events(self, limit: int = 50) -> list[dict[str, Any]]:
        items = list(self._events)[-limit:]
        return [e.to_dict() for e in items]

    def process_frame(
        self,
        frame: ThermalFrame,
        *,
        frame_index: int | None = None,
        dt_override_s: float | None = None,
        extract_matte: bool = True,
        radar: dict[str, Any] | None = None,
        thermal_stale: bool = False,
    ) -> dict[str, Any]:
        """Run the full analytics pipeline on one frame and return a JSON-serializable summary."""
        if frame_index is not None:
            self._frame_idx = frame_index
        else:
            self._frame_idx += 1

        if not self.cfg.enabled:
            self.last_matte = None
            bed_s = self.bed.summary()
            fall_s = {"state": "NORMAL", "max_confidence": 0.0, "active_track_ids": [], "confirmed_falls_total": self.fall.confirmed_falls_total}
            ltc_s = self.ltc.summary(bed_s)
            fusion_s = self.fusion.update(
                radar=radar,
                bed_summary=bed_s,
                fall_summary=fall_s,
                ltc_summary=ltc_s,
                person_count=0,
                disability_level=self.cfg.disability_level,
                dt_s=0.2,
                emit_fn=None,
                thermal_stale=True,
            )
            return {
                "enabled": False,
                "engine_backend": self.active_backend,
                "device_profile": self.cfg.device_profile,
                "scene_separation": None,
                "person_count": 0,
                "tracks": [],
                "bed": bed_s,
                "fall": fall_s,
                "ltc": ltc_s,
                "fusion": fusion_s,
                "matte": None,
                "alerts": [],
                "recent_events": self.recent_events(12),
                "config": {
                    "bed_roi": self.cfg.bed_roi.to_dict() if self.cfg.bed_roi else None,
                    "mount_mode": self.cfg.mount_mode,
                    "floor_zone_y_ratio": self.cfg.floor_zone_y_ratio,
                    "disability_level": self.cfg.disability_level,
                    "perception_backend": self.cfg.perception_backend,
                    "device_profile": self.cfg.device_profile,
                },
            }

        t0 = time.perf_counter()
        dt_s, raw_gap_s, reboot = self._compute_step_timing(frame, dt_override_s)
        self._elapsed_s += dt_s
        self._record_integrity(frame, dt_s, raw_gap_s=raw_gap_s, reboot=reboot)

        # 1. Human Detection (ML SceneNet or heuristic fallback)
        try:
            detections = self.detector.detect(frame.temp_c, dt_s=dt_s)
        except Exception as exc:
            if self.active_backend == "ml":
                _LOGGER.warning("ML detector failed at runtime (%s); falling back to heuristic backend", exc)
                self._ml_runtime_failed = True
                self.active_backend = "heuristic"
                self._heuristic_detector.reset()
                detections = self._heuristic_detector.detect(frame.temp_c, dt_s=dt_s)
            else:
                raise

        # 1b. Person-Only Soft Foreground Matte (reuses detector's t_med, bg & confirmed mask)
        matte_res = self.matte.extract(frame.temp_c, self.detector, detections) if extract_matte else None
        self.last_matte = matte_res

        # 2. Multi-Object Tracking
        # During close-up handheld camera-handling frames, clear active tracks immediately
        # so prior ghost/coasting boxes cannot linger on top of the close-up face/hand!
        if self.detector.last_camera_handling:
            self.tracker.reset()
            tracks = []
        else:
            tracks = self.tracker.update(detections, dt_s=dt_s, ambient_c=self.detector.last_ambient_c)

        # 3. Posture & Role Classification
        portable_mode = (self.cfg.device_profile == "portable_ir_service")
        ml_action_preds: dict[int, tuple[dict[str, float], dict[str, float]]] = {}
        if self.active_backend == "ml" and not portable_mode and tracks:
            try:
                ml_action_preds = self._ml_action.predict_tracks(tracks)
            except Exception:
                ml_action_preds = {}

        for tr in tracks:
            pred = ml_action_preds.get(tr.track_id)
            if pred is not None:
                p_probs, a_probs = pred
                tr.action_probs = a_probs
                update_track_posture(tr, self.cfg, dt_s, ml_posture_probs=p_probs)
            else:
                tr.action_probs = None
                tr.posture_probs = None
                update_track_posture(tr, self.cfg, dt_s)
        assign_roles(tracks, self.cfg, assess_active=self.ltc.assessment_session.active)

        # 4. Bed Occupancy State Machine
        bed_summary = self.bed.update(tracks, dt_s=dt_s, emit_fn=self._emit_event)

        # 5. Multi-Cue Fall Detection (skipped in portable_ir_service SKU)
        if portable_mode:
            for tr in tracks:
                tr.fall_state = "NORMAL"
                tr.fall_confidence = 0.0
                tr.fall_cues = {"portable_service_mode": True}
            fall_summary = {
                "state": "NORMAL",
                "max_confidence": 0.0,
                "active_track_ids": [],
                "confirmed_falls_total": self.fall.confirmed_falls_total,
            }
        else:
            fall_summary = self.fall.update(tracks, dt_s=dt_s, emit_fn=self._emit_event)

        # 6. 长护险“三假”反欺诈引擎
        ml_bed_mask = getattr(self.detector, "last_bed_mask", None)
        ltc_summary = self.ltc.update(
            tracks,
            bed_summary=bed_summary,
            dt_s=dt_s,
            emit_fn=self._emit_event,
            fall_confirmed_total=self.fall.confirmed_falls_total,
            ml_bed_mask=ml_bed_mask,
        )

        # 7. 热成像 × 毫米波雷达双模态融合核验
        fusion_summary = self.fusion.update(
            radar=radar,
            bed_summary=bed_summary,
            fall_summary=fall_summary,
            ltc_summary=ltc_summary,
            person_count=len(tracks),
            disability_level=self.cfg.disability_level,
            dt_s=dt_s,
            emit_fn=self._emit_event,
            thermal_stale=thermal_stale,
        )

        # Build concise active alert banners for UI
        alerts: list[dict[str, str]] = []
        if fall_summary["state"] == "FALL_CONFIRMED":
            corr = "（毫米波雷达同步确认已离床）" if fusion_summary.get("fall_radar_corroborated") else ""
            alerts.append({"level": "critical", "code": "FALL_CONFIRMED", "text": f"⚠ 确认跌倒告警！请立即响应处置{corr}"})
        elif fall_summary["state"] == "FALL_SUSPECTED":
            alerts.append({"level": "warn", "code": "FALL_SUSPECTED", "text": "疑似跌倒（倒地滞留确认中…）"})

        if fusion_summary.get("spoof_suspected"):
            alerts.append({
                "level": "critical",
                "code": "FUSION_NON_LIVING_BED_HEAT",
                "text": "⚠ 疑似电热毯/热水袋等非活体热源冒充在床（雷达无心肺及在床信号）",
            })
        if fusion_summary.get("vital_abnormal") and fusion_summary.get("vital_abnormal_label"):
            alerts.append({
                "level": "warn",
                "code": f"RADAR_{fusion_summary['vital_abnormal']}",
                "text": f"毫米波体征异常：{fusion_summary['vital_abnormal_label']}",
            })

        if ltc_summary["fake_disability"]["verdict"] == "SUSPECT_FAKE_DISABILITY":
            dual_tag = " · 雷达同步离床印证" if fusion_summary.get("dual_fake_disability_boost") else ""
            alerts.append({
                "level": "critical",
                "code": "FAKE_DISABILITY",
                "text": f"⚠ 疑似假失能：{'；'.join(ltc_summary['fake_disability']['reasons'][:2])}{dual_tag}",
            })
        if ltc_summary["fake_assessment"]["verdict"].startswith("SUSPECT_FAKE_ASSESSMENT"):
            alerts.append({
                "level": "critical",
                "code": ltc_summary["fake_assessment"]["verdict"],
                "text": f"⚠ {ltc_summary['fake_assessment']['verdict_label']}",
            })
        if ltc_summary["fake_service"]["verdict"].startswith("SUSPECT_FAKE_SERVICE"):
            alerts.append({
                "level": "critical",
                "code": ltc_summary["fake_service"]["verdict"],
                "text": f"⚠ {ltc_summary['fake_service']['verdict_label']}",
            })

        proc_ms = (time.perf_counter() - t0) * 1000.0
        result = {
            "enabled": True,
            "engine_backend": self.active_backend,
            "device_profile": self.cfg.device_profile,
            "scene_separation": getattr(self.detector, "last_scene_separation", None),
            "elapsed_s": round(self._elapsed_s, 2),
            "dt_s": round(dt_s, 3),
            "proc_ms": round(proc_ms, 2),
            "ambient_c": round(self.detector.last_ambient_c, 2),
            "estimated_noise_c": round(self.detector.last_estimated_noise_c, 3),
            "sw_denoise_active": self.detector.last_sw_denoise_active,
            "camera_handling": self.detector.last_camera_handling,
            "raw_detection_count": len(detections),
            "person_count": len(tracks),
            "tracks": [t.to_dict() for t in tracks],
            "bed": bed_summary,
            "fall": fall_summary,
            "ltc": ltc_summary,
            "fusion": fusion_summary,
            "matte": (
                {
                    **matte_res.to_summary_dict(),
                    "rejected_non_human": self.detector.last_rejected_contour_count,
                }
                if matte_res is not None
                else None
            ),
            "alerts": alerts,
            "recent_events": self.recent_events(12),
            "config": {
                "bed_roi": self.cfg.bed_roi.to_dict() if self.cfg.bed_roi else None,
                "mount_mode": self.cfg.mount_mode,
                "floor_zone_y_ratio": self.cfg.floor_zone_y_ratio,
                "disability_level": self.cfg.disability_level,
                "perception_backend": self.cfg.perception_backend,
                "device_profile": self.cfg.device_profile,
            },
        }
        self._last_result = result
        return result

    def evaluate_live_fusion(
        self,
        radar: dict[str, Any] | None,
        *,
        thermal_stale: bool = False,
        dt_s: float = 0.0,
        mutate: bool = False,
    ) -> dict[str, Any]:
        """Refresh dual-modal fusion summary using latest radar snapshot (read-only by default)."""
        base = self._last_result
        bed_sum = (base.get("bed") if base else None) or self.bed.summary()
        fall_sum = (base.get("fall") if base else None) or {
            "state": "NORMAL",
            "max_confidence": 0.0,
            "active_track_ids": [],
            "confirmed_falls_total": self.fall.confirmed_falls_total,
        }
        ltc_sum = (base.get("ltc") if base else None) or self.ltc.summary(bed_sum)
        person_count = int(base.get("person_count", 0)) if base else 0
        return self.fusion.update(
            radar=radar,
            bed_summary=bed_sum,
            fall_summary=fall_sum,
            ltc_summary=ltc_sum,
            person_count=person_count,
            disability_level=self.cfg.disability_level,
            dt_s=dt_s,
            emit_fn=None,
            thermal_stale=thermal_stale,
            mutate=mutate,
        )


def analyze_dataset_business(
    dataset: OfflineDataset,
    config: AnalyticsConfig,
    *,
    stride: int = 1,
    audit_mode: str = "auto",
) -> dict[str, Any]:
    """Run the complete business algorithm pipeline across an offline .bin dataset.

    audit_mode:
      - "auto": continuously monitors bed/fall/fake_disability/staged-assessment + auto care visits
      - "service_order": evaluates the entire dataset as one home-care service order (反假服务工单)
      - "assessment_order": evaluates the dataset as an onsite disability assessment (反假评估工单)
    """
    t_start = time.perf_counter()
    pipe = ThermalAnalyticsPipeline(config=config)
    if audit_mode == "service_order":
        pipe.ltc.start_service_session(emit_fn=pipe._emit_event)
    elif audit_mode == "assessment_order":
        pipe.ltc.start_assessment_session(emit_fn=pipe._emit_event)

    total = dataset.frame_count
    step = max(1, int(stride))
    processed = 0
    person_counts: list[int] = []
    timeline_points: list[dict[str, Any]] = []
    sample_interval = max(1, (total // step) // 120)

    last_out: dict[str, Any] | None = None
    for idx in range(0, total, step):
        fr = dataset.get_frame(idx, verify_crc=False)
        out = pipe.process_frame(fr, frame_index=idx, extract_matte=False)
        last_out = out
        processed += 1
        person_counts.append(out["person_count"])
        if processed % sample_interval == 0 or idx == total - 1:
            hhmmss = dataset.frame_hhmmss[idx] if 0 <= idx < len(dataset.frame_hhmmss) else ""
            timeline_points.append({
                "frame_index": idx,
                "t_s": out["elapsed_s"],
                "hhmmss": hhmmss,
                "wall_time": format_hhmmss(hhmmss),
                "persons": out["person_count"],
                "bed_state": out["bed"]["state"],
                "fall_state": out["fall"]["state"],
            })

    # Finalize open service/assessment sessions to compute terminal verdicts
    if audit_mode == "service_order":
        pipe.ltc.stop_service_session(emit_fn=pipe._emit_event)
    elif audit_mode == "assessment_order":
        pipe.ltc.stop_assessment_session(emit_fn=pipe._emit_event)
    else:
        pipe.ltc.finalize_offline_audit(emit_fn=pipe._emit_event)

    wall_s = time.perf_counter() - t_start
    bed_sum = pipe.bed.summary()
    ltc_sum = pipe.ltc.summary(bed_sum)
    fall_sum = {
        "state": last_out["fall"]["state"] if last_out else "NORMAL",
        "confirmed_falls_total": pipe.fall.confirmed_falls_total,
    }

    zero_frames = sum(1 for c in person_counts if c == 0)
    one_frames = sum(1 for c in person_counts if c == 1)
    multi_frames = sum(1 for c in person_counts if c >= 2)
    denom = max(1, len(person_counts))

    enriched_events: list[dict[str, Any]] = []
    for ev in pipe._events:
        d = ev.to_dict()
        fidx = d.get("frame_index")
        hhmmss = (
            dataset.frame_hhmmss[fidx]
            if isinstance(fidx, int) and 0 <= fidx < len(dataset.frame_hhmmss)
            else ""
        )
        d["hhmmss"] = hhmmss
        d["wall_time"] = format_hhmmss(hhmmss)
        enriched_events.append(d)

    return {
        "dataset_id": dataset.dataset_id,
        "dataset_name": dataset.name,
        "audit_mode": audit_mode,
        "total_frames": total,
        "processed_frames": processed,
        "stride": step,
        "elapsed_video_s": round(pipe._elapsed_s, 1),
        "wall_compute_s": round(wall_s, 2),
        "compute_fps": round(processed / max(1e-3, wall_s), 1),
        "presence_breakdown": {
            "empty_pct": round(100.0 * zero_frames / denom, 1),
            "single_pct": round(100.0 * one_frames / denom, 1),
            "multi_pct": round(100.0 * multi_frames / denom, 1),
            "max_persons": max(person_counts) if person_counts else 0,
            "avg_persons": round(sum(person_counts) / denom, 2),
        },
        "bed": bed_sum,
        "fall": fall_sum,
        "ltc": ltc_sum,
        "events": enriched_events,
        "timeline": timeline_points,
        "config": config.to_dict(),
    }
