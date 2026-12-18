"""Dual-modal (MI1602 LWIR x Hecaray K-6011-M / ADT6101 60GHz radar) 30s installation live self-check."""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from ..protocol import HEIGHT, WIDTH
from ..radar_client import BR_VALID_MAX, BR_VALID_MIN, HR_VALID_MAX, HR_VALID_MIN
from .bed_calibrator import AutoBedAccumulator, BedCalibrationResult
from .config import AnalyticsConfig, BedROI

RECOMMENDED_MOUNT_SPEC: dict[str, Any] = {
    "primary_wall": "床侧墙（距个体仰卧心脏纵轴 Δx = 75 cm）",
    "height_cm": 110,
    "lateral_offset_cm": 75,
    "optical_depression_deg": "50° ~ 55°（优选 52°~55°）",
    "expected_slant_distance_m": 1.19,
    "radar_max_range_m": 1.5,
    "radar_half_fov_deg": 25.0,
    "headboard_alt": "若装于床头墙偏 75 cm，必须支架水平内旋 ~50°、下俯 45°~50° 对准胸腔（斜距 ~1.33 m）",
}

TOTAL_PIXELS = float(WIDTH * HEIGHT)
MIN_BED_ROI_PCT = 8.0
MAX_BED_ROI_PCT = 85.0
MIN_THERMAL_LIVE_FRAMES = 5
MIN_CRC_PASS_PCT = 99.0
MAX_OCCLUDED_PCT = 10.0
MIN_SOLO_IN_BED_RATIO = 0.60
MIN_RADAR_VALID_SAMPLES = 2
MIN_RADAR_VALID_DURATION_S = 5.0


def _extract_bed_roi(config: AnalyticsConfig | dict[str, Any] | None, analytics_res: dict[str, Any] | None) -> BedROI | None:
    if isinstance(config, AnalyticsConfig):
        if config.bed_roi is not None:
            return config.bed_roi.normalized()
    elif isinstance(config, dict):
        roi = BedROI.from_dict(config.get("bed_roi"))
        if roi is not None:
            return roi
    if isinstance(analytics_res, dict):
        cfg_d = analytics_res.get("config")
        if isinstance(cfg_d, dict):
            roi = BedROI.from_dict(cfg_d.get("bed_roi"))
            if roi is not None:
                return roi
    return None


def _extract_mount_mode(config: AnalyticsConfig | dict[str, Any] | None, analytics_res: dict[str, Any] | None) -> str:
    mode = ""
    if isinstance(config, AnalyticsConfig):
        mode = config.mount_mode
    elif isinstance(config, dict) and config.get("mount_mode"):
        mode = str(config["mount_mode"])
    elif isinstance(analytics_res, dict) and isinstance(analytics_res.get("config"), dict):
        mode = str(analytics_res["config"].get("mount_mode") or "")
    return mode if mode in ("side_angled", "top_down") else "side_angled"


def _to_float_in_range(val: Any, lo: float, hi: float) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if num != num or not (lo <= num <= hi):
        return None
    return num


class InstallationSelfCheckManager:
    """Stateful 30s installer acceptance engine for MI1602 + K-6011-M co-housed hardware."""

    def __init__(self, device_id: str = "ASH01202") -> None:
        self._lock = threading.Lock()
        self.reset(device_id)

    def reset(self, device_id: str | None = None) -> None:
        with self._lock:
            self._device_id = (device_id or getattr(self, "_device_id", "ASH01202")).strip() or "ASH01202"
            self._state: str = "IDLE"  # IDLE | RUNNING | PASSED | FAILED | STOPPED
            self._duration_s: float = 30.0
            self._started_mono: float | None = None
            self._finished_mono: float | None = None
            self._started_epoch: float | None = None
            self._finished_epoch: float | None = None

            self._has_baseline: bool = False
            self._base_total_frames: int = 0
            self._base_crc_verified: int = 0
            self._base_crc_ok: int = 0
            self._base_occluded_frames: int = 0
            self._base_crc_errors: int = 0

            self._thermal_live_ticks: int = 0
            self._last_stream_live: bool = False
            self._last_crc_rate_pct: float | None = None
            self._last_occluded_pct: float | None = None
            self._analytics_ticks: int = 0
            self._solo_in_bed_ticks: int = 0
            self._multi_person_ticks: int = 0
            self._max_person_count: int = 0
            self._last_bed_state: str = "NO_BED_ROI"
            self._bed_roi: BedROI | None = None
            self._auto_bed_enabled: bool = False
            self._bed_calibrator: AutoBedAccumulator | None = None
            self._candidate_bed_res: BedCalibrationResult | None = None
            self._candidate_bed_mask: np.ndarray | None = None
            self._candidate_bed_key: tuple | None = None

            self._radar_fresh_ticks: int = 0
            self._radar_in_bed_ticks: int = 0
            self._radar_valid_samples: int = 0
            self._radar_valid_duration_s: float = 0.0
            self._last_radar_valid_stamp: str | None = None
            self._last_radar_valid_mono: float | None = None
            self._latest_hr: float | None = None
            self._latest_br: float | None = None

    def is_running(self) -> bool:
        with self._lock:
            return self._state == "RUNNING"

    def start(
        self,
        device_id: str,
        *,
        duration_s: float = 30.0,
        baseline_integrity: dict[str, Any] | None = None,
        stream_status: dict[str, Any] | None = None,
        config: AnalyticsConfig | dict[str, Any] | None = None,
        auto_bed: bool | None = None,
        now_mono: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            clean_dev = (device_id or "").strip() or self._device_id
            dur = max(5.0, min(60.0, float(duration_s)))
            t_m = time.monotonic() if now_mono is None else float(now_mono)

            self._device_id = clean_dev
            self._state = "RUNNING"
            self._duration_s = dur
            self._started_mono = t_m
            self._finished_mono = None
            self._started_epoch = time.time()
            self._finished_epoch = None

            if isinstance(baseline_integrity, dict):
                self._has_baseline = True
                self._base_total_frames = int(baseline_integrity.get("total_frames") or 0)
                self._base_crc_verified = int(baseline_integrity.get("crc_verified_frames") or 0)
                if "crc_ok_frames" in baseline_integrity:
                    self._base_crc_ok = int(baseline_integrity.get("crc_ok_frames") or 0)
                else:
                    pct = float(baseline_integrity.get("crc_pass_rate_pct") or 0.0)
                    self._base_crc_ok = int(round(self._base_crc_verified * pct / 100.0))
                self._base_occluded_frames = int(baseline_integrity.get("occluded_frames") or 0)
            else:
                self._has_baseline = False
                self._base_total_frames = 0
                self._base_crc_verified = 0
                self._base_crc_ok = 0
                self._base_occluded_frames = 0

            self._base_crc_errors = int((stream_status or {}).get("crc_errors") or 0)

            self._thermal_live_ticks = 0
            self._last_stream_live = bool((stream_status or {}).get("stream_state") == "live")
            self._last_crc_rate_pct = None
            self._last_occluded_pct = None
            self._analytics_ticks = 0
            self._solo_in_bed_ticks = 0
            self._multi_person_ticks = 0
            self._max_person_count = 0
            self._last_bed_state = "NO_BED_ROI"
            self._bed_roi = _extract_bed_roi(config, None)
            self._auto_bed_enabled = (self._bed_roi is None) if auto_bed is None else bool(auto_bed)
            self._candidate_bed_res = None
            self._candidate_bed_mask = None
            self._candidate_bed_key = None
            if self._auto_bed_enabled:
                self._bed_calibrator = AutoBedAccumulator(
                    mount_mode=_extract_mount_mode(config, None),
                    source="auto_install_check",
                    min_eligible_frames=6,
                    preview_min_frames=4,
                )
            else:
                self._bed_calibrator = None

            self._radar_fresh_ticks = 0
            self._radar_in_bed_ticks = 0
            self._radar_valid_samples = 0
            self._radar_valid_duration_s = 0.0
            self._last_radar_valid_stamp = None
            self._last_radar_valid_mono = None
            self._latest_hr = None
            self._latest_br = None
            return self._build_status_locked(t_m)

    def stop(self, *, now_mono: float | None = None) -> dict[str, Any]:
        with self._lock:
            t_m = time.monotonic() if now_mono is None else float(now_mono)
            if self._state == "RUNNING":
                self._finished_mono = t_m
                self._finished_epoch = time.time()
                self._state = "STOPPED"
            return self._build_status_locked(t_m)

    def observe(
        self,
        *,
        device_id: str | None = None,
        stream_status: dict[str, Any] | None = None,
        integrity: dict[str, Any] | None = None,
        analytics_res: dict[str, Any] | None = None,
        radar_snap: dict[str, Any] | None = None,
        config: AnalyticsConfig | dict[str, Any] | None = None,
        human_mask: np.ndarray | None = None,
        t_med: np.ndarray | None = None,
        camera_handling_rejected: bool = False,
        now_mono: float | None = None,
        new_frame: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            t_m = time.monotonic() if now_mono is None else float(now_mono)
            if self._state != "RUNNING":
                return self._build_status_locked(t_m)
            if device_id and device_id.strip() != self._device_id:
                return self._build_status_locked(t_m)

            roi = _extract_bed_roi(config, analytics_res)
            if roi is not None or config is not None:
                self._bed_roi = roi

            is_frame_tick = (integrity is not None or analytics_res is not None) if new_frame is None else bool(new_frame)

            st_state = str((stream_status or {}).get("stream_state") or "")
            cached_burst = bool((stream_status or {}).get("cached_burst_only"))
            stream_live = (st_state == "live") and not cached_burst
            self._last_stream_live = stream_live

            if is_frame_tick:
                if stream_live:
                    self._thermal_live_ticks += 1
                elif analytics_res is not None and not stream_status:
                    # Synthetic analytics-only call without explicit stream_status
                    self._thermal_live_ticks += 1

                if isinstance(integrity, dict):
                    self._update_integrity_locked(integrity, stream_status)

                if isinstance(analytics_res, dict) and analytics_res.get("enabled", True):
                    self._analytics_ticks += 1
                    p_cnt = int(analytics_res.get("person_count") or 0)
                    self._max_person_count = max(self._max_person_count, p_cnt)
                    bed_info = analytics_res.get("bed") or {}
                    bed_state = str(bed_info.get("state") or "NO_BED_ROI")
                    self._last_bed_state = bed_state

                    became_eligible = False
                    if (
                        self._auto_bed_enabled
                        and self._bed_calibrator is not None
                        and human_mask is not None
                        and t_med is not None
                    ):
                        tracks = analytics_res.get("tracks") or []
                        amb_raw = analytics_res.get("ambient_c")
                        amb_c = float(amb_raw) if amb_raw is not None else 20.0
                        dt_raw = analytics_res.get("dt_s")
                        dt_s = float(dt_raw) if dt_raw is not None else 0.1
                        cam_rej = bool(camera_handling_rejected or analytics_res.get("camera_handling", False))
                        prev_elig = self._bed_calibrator.eligible_frames
                        self._bed_calibrator.observe(
                            t_med,
                            human_mask,
                            tracks,
                            p_cnt,
                            amb_c,
                            radar_snap=radar_snap,
                            camera_handling_rejected=cam_rej,
                            dt_s=dt_s,
                        )
                        became_eligible = self._bed_calibrator.eligible_frames > prev_elig
                        self._refresh_candidate_bed_locked(allow_preview=True)

                    if p_cnt >= 2:
                        self._multi_person_ticks += 1
                    elif p_cnt == 1:
                        if bed_state in ("IN_BED", "BED_EDGE"):
                            self._solo_in_bed_ticks += 1
                        elif self._auto_bed_enabled and bed_state == "NO_BED_ROI":
                            if self._candidate_bed_mask is not None and human_mask is not None:
                                h_bool = np.asarray(human_mask, dtype=bool)
                                h_area = int(h_bool.sum())
                                ov = (
                                    int((h_bool & self._candidate_bed_mask).sum()) / float(h_area)
                                    if h_area > 0
                                    else 0.0
                                )
                                if ov >= 0.34 or became_eligible:
                                    self._solo_in_bed_ticks += 1
                            elif became_eligible:
                                self._solo_in_bed_ticks += 1

            self._update_radar_locked(radar_snap, t_m)
            self._maybe_finalize_locked(t_m)
            return self._build_status_locked(t_m)

    def status(self, *, now_mono: float | None = None) -> dict[str, Any]:
        with self._lock:
            t_m = time.monotonic() if now_mono is None else float(now_mono)
            if self._state == "RUNNING":
                self._maybe_finalize_locked(t_m)
            return self._build_status_locked(t_m)

    def _update_integrity_locked(self, integrity: dict[str, Any], stream_status: dict[str, Any] | None) -> None:
        if "total_frames" in integrity and "crc_verified_frames" in integrity:
            tot = int(integrity.get("total_frames") or 0)
            crc_v = int(integrity.get("crc_verified_frames") or 0)
            if "crc_ok_frames" in integrity:
                crc_ok = int(integrity.get("crc_ok_frames") or 0)
            else:
                pct = float(integrity.get("crc_pass_rate_pct") or 0.0)
                crc_ok = int(round(crc_v * pct / 100.0))
            occ = int(integrity.get("occluded_frames") or 0)

            d_tot = max(0, tot - (self._base_total_frames if self._has_baseline else 0))
            d_v = max(0, crc_v - (self._base_crc_verified if self._has_baseline else 0))
            d_ok = max(0, crc_ok - (self._base_crc_ok if self._has_baseline else 0))
            d_occ = max(0, occ - (self._base_occluded_frames if self._has_baseline else 0))
            if d_v > 0:
                self._last_crc_rate_pct = round(100.0 * min(d_ok, d_v) / d_v, 2)
            elif "crc_pass_rate_pct" in integrity and not self._has_baseline:
                self._last_crc_rate_pct = float(integrity["crc_pass_rate_pct"])
            if d_tot > 0:
                self._last_occluded_pct = round(100.0 * min(d_occ, d_tot) / d_tot, 2)
            elif "occluded_pct" in integrity and not self._has_baseline:
                self._last_occluded_pct = float(integrity["occluded_pct"])
        else:
            if "crc_pass_rate_pct" in integrity and integrity["crc_pass_rate_pct"] is not None:
                self._last_crc_rate_pct = float(integrity["crc_pass_rate_pct"])
            if "occluded_pct" in integrity and integrity["occluded_pct"] is not None:
                self._last_occluded_pct = float(integrity["occluded_pct"])

        if stream_status and "crc_errors" in stream_status and self._thermal_live_ticks > 0:
            d_err = max(0, int(stream_status.get("crc_errors") or 0) - self._base_crc_errors)
            if d_err > 0 and self._last_crc_rate_pct is None:
                ok_est = max(0, self._thermal_live_ticks - d_err)
                self._last_crc_rate_pct = round(100.0 * ok_est / self._thermal_live_ticks, 2)

    def _update_radar_locked(self, radar_snap: dict[str, Any] | None, now_m: float) -> None:
        if not isinstance(radar_snap, dict) or not radar_snap.get("available"):
            self._last_radar_valid_mono = None
            return
        if not radar_snap.get("fresh"):
            self._last_radar_valid_mono = None
            return

        self._radar_fresh_ticks += 1
        is_bed = radar_snap.get("is_bed") is True
        hr = _to_float_in_range(radar_snap.get("hr"), HR_VALID_MIN, HR_VALID_MAX)
        br = _to_float_in_range(radar_snap.get("br"), BR_VALID_MIN, BR_VALID_MAX)
        if is_bed:
            self._radar_in_bed_ticks += 1

        if is_bed and hr is not None and br is not None:
            self._latest_hr = round(hr, 1)
            self._latest_br = round(br, 1)
            if self._last_radar_valid_mono is not None and now_m >= self._last_radar_valid_mono:
                self._radar_valid_duration_s += min(5.0, now_m - self._last_radar_valid_mono)
            self._last_radar_valid_mono = now_m

            stamp = radar_snap.get("created_at") or radar_snap.get("timestamp_epoch")
            stamp_str = str(stamp).strip() if stamp is not None and str(stamp).strip() else None
            if stamp_str is None or stamp_str != self._last_radar_valid_stamp:
                self._radar_valid_samples += 1
                self._last_radar_valid_stamp = stamp_str
        else:
            self._last_radar_valid_mono = None

    def _evaluate_checks_locked(self) -> tuple[list[dict[str, Any]], list[str], bool]:
        running = self._state == "RUNNING"
        tips: list[str] = []

        # C1: Thermal link, CRC >= 99%, anti-occlusion <= 10%
        crc_pct = self._last_crc_rate_pct
        occ_pct = 0.0 if self._last_occluded_pct is None else self._last_occluded_pct
        c1_ok = (
            self._thermal_live_ticks >= MIN_THERMAL_LIVE_FRAMES
            and (crc_pct is not None and crc_pct >= MIN_CRC_PASS_PCT)
            and occ_pct <= MAX_OCCLUDED_PCT
        )
        c1_status = "PASS" if c1_ok else ("WAIT" if running else "FAIL")
        c1_detail = (
            f"有效帧 {self._thermal_live_ticks} · CRC {crc_pct:.1f}% · 遮挡 {occ_pct:.1f}%"
            if crc_pct is not None
            else f"有效帧 {self._thermal_live_ticks}（至少需 {MIN_THERMAL_LIVE_FRAMES} 帧）"
        )
        if not c1_ok:
            if self._thermal_live_ticks < MIN_THERMAL_LIVE_FRAMES or not self._last_stream_live:
                tips.append("热像流未持续在线或有效采样不足 5 帧，请检查设备推流与供电。")
            if crc_pct is not None and crc_pct < MIN_CRC_PASS_PCT:
                tips.append("热像帧 CRC-16 通过率低于 99%，请检查 MI1602 10-pin FPC 排线接触与 3.3V 供电。")
            if occ_pct > MAX_OCCLUDED_PCT:
                tips.append("检测到镜头低梯度遮挡（>10%），请移除遮挡物或确认外壳窗片采用硅/锗/硫系红外窗片（禁普通玻璃/亚克力）。")

        # C2: BedROI calibrated & geometry area 8%..85%
        cand_roi = (
            self._candidate_bed_res.bed_roi
            if (self._auto_bed_enabled and self._candidate_bed_res is not None and self._candidate_bed_res.bed_roi is not None)
            else None
        )
        active_roi = cand_roi if cand_roi is not None else self._bed_roi
        bed_pct = round(100.0 * active_roi.area / TOTAL_PIXELS, 1) if active_roi is not None else 0.0
        c2_ok = active_roi is not None and (MIN_BED_ROI_PCT <= bed_pct <= MAX_BED_ROI_PCT)
        c2_status = "PASS" if c2_ok else ("WAIT" if (running and active_roi is None) else "FAIL")
        if active_roi is None:
            if self._auto_bed_enabled and self._bed_calibrator is not None and self._bed_calibrator.total_frames > 0:
                c2_detail = (
                    self._candidate_bed_res.summary
                    if (self._candidate_bed_res is not None and not running)
                    else "正在采集卧姿热轮廓以自动识别床位…"
                )
                if not running:
                    tips.append("未能自动识别床位：请受检者单人仰卧于床上保持静止，或在主画面手动框选床区。")
            else:
                c2_detail = "尚未标定床区"
                tips.append("请先在主画面点击「标定床区」，拖拽框选老人日常仰卧床面区域。")
        else:
            if cand_roi is not None and self._candidate_bed_res is not None:
                c2_detail = f"自动拟合占画幅 {bed_pct:.1f}% · 倾角 {self._candidate_bed_res.angle_deg:.0f}°"
            else:
                b = active_roi
                c2_detail = f"({b.x0},{b.y0})→({b.x1},{b.y1}) 占画幅 {bed_pct:.1f}%"
            if bed_pct < MIN_BED_ROI_PCT:
                tips.append(f"床区占比仅 {bed_pct:.1f}%（<8%），疑似俯角过平或距床过远（易超 K6 1.5m 上限），请按床侧墙 110cm、偏心脏轴 75cm、光轴俯角 50°~55° 调优。")
            elif bed_pct > MAX_BED_ROI_PCT:
                tips.append(f"床区占比 {bed_pct:.1f}%（>85%）过大，机位过近或俯角太陡，床沿跌倒视野将受限。")

        # C3: Solo in-bed lock >= 60%, warn if caregiver stands near bed (>=2 people)
        solo_ratio = (self._solo_in_bed_ticks / self._analytics_ticks) if self._analytics_ticks > 0 else 0.0
        multi_ratio = (self._multi_person_ticks / self._analytics_ticks) if self._analytics_ticks > 0 else 0.0
        c3_ok = (self._analytics_ticks >= 3) and (solo_ratio >= MIN_SOLO_IN_BED_RATIO) and (multi_ratio <= 0.35)
        c3_status = "PASS" if c3_ok else ("WAIT" if running else "FAIL")
        c3_detail = (
            f"单人在床占比 {solo_ratio * 100:.0f}%（要求 ≥60%）"
            + (f" · 检出多人 {self._multi_person_ticks} 帧" if self._multi_person_ticks > 0 else "")
        )
        if self._multi_person_ticks > 0:
            tips.append("自检时床边勿留陪护人员，避免多人干扰 K6 60GHz 单人波束。")
        elif not c3_ok:
            if active_roi is None:
                tips.append("待标定床区后方能锁定热像单人在床状态。")
            else:
                tips.append(f"热像单人在床锁定仅 {solo_ratio * 100:.0f}%（<60%），请受检者静卧于床区内完成测试。")

        # C4: K-6011-M <=1.5m fresh, isBed=True, valid HR & BR (>=2 samples or >=5s)
        c4_ok = (self._radar_fresh_ticks > 0) and (
            self._radar_valid_samples >= MIN_RADAR_VALID_SAMPLES
            or self._radar_valid_duration_s >= MIN_RADAR_VALID_DURATION_S
        )
        c4_status = "PASS" if c4_ok else ("WAIT" if running else "FAIL")
        if self._radar_fresh_ticks == 0:
            c4_detail = "暂未收到在线雷达遥测"
            tips.append("未收到 K-6011-M 雷达实时心肺数据，请检查雷达供电/串口及设备联网上报。")
        elif c4_ok:
            c4_detail = (
                f"已锁定活体 HR {self._latest_hr:.0f} bpm · BR {self._latest_br:.0f} 次/分"
                f"（有效 {self._radar_valid_samples} 包 / {self._radar_valid_duration_s:.1f}s）"
            )
        else:
            c4_detail = (
                f"在线 {self._radar_fresh_ticks} 次 · 在床 {self._radar_in_bed_ticks} 次 · "
                f"心肺有效 {self._radar_valid_samples} 包"
            )
            if c3_ok or self._solo_in_bed_ticks > 0:
                tips.append(
                    "热像已见单人在床，但 K6（≤1.5m / 50°×50°）未稳态检出心肺：请核查"
                    "① 机身到胸腔斜距是否 ≤1.5m（推荐床侧墙高 110cm、偏心脏轴 75cm、光轴俯角 50°~55°，斜距约 1.19m）；"
                    "② 若装于床头墙偏 75cm，必须水平内旋 ~50° 且下俯 45°~50° 对准胸腔，避免离轴 >25° 脱靶。"
                )
            else:
                tips.append("受检者安稳仰卧正对雷达胸腔方向约 10 秒后，观察心率/呼吸数值是否收敛。")

        checks = [
            {"id": "C1_THERMAL_LINK", "title": "热像链路与防遮挡", "status": c1_status, "passed": c1_ok, "detail": c1_detail},
            {"id": "C2_BED_ROI_GEOMETRY", "title": "床区标定与视场几何", "status": c2_status, "passed": c2_ok, "detail": c2_detail},
            {"id": "C3_THERMAL_IN_BED_LOCK", "title": "单人仰卧入床锁定", "status": c3_status, "passed": c3_ok, "detail": c3_detail},
            {"id": "C4_K6_RADAR_VITALS", "title": "K6 ≤1.5m 活体心肺锁定", "status": c4_status, "passed": c4_ok, "detail": c4_detail},
        ]
        dedup_tips = list(dict.fromkeys(tips))
        all_ok = c1_ok and c2_ok and c3_ok and c4_ok
        return checks, dedup_tips, all_ok

    def _refresh_candidate_bed_locked(self, *, allow_preview: bool) -> None:
        if not self._auto_bed_enabled or self._bed_calibrator is None:
            return
        res = self._bed_calibrator.solve(allow_preview=allow_preview)
        self._candidate_bed_res = res
        roi = res.bed_roi
        if roi is not None:
            key = (roi.x0, roi.y0, roi.x1, roi.y1, tuple(roi.polygon) if roi.polygon else None)
            if key != self._candidate_bed_key:
                self._candidate_bed_key = key
                self._candidate_bed_mask = roi.build_mask()
        else:
            self._candidate_bed_key = None
            self._candidate_bed_mask = None

    def _maybe_finalize_locked(self, now_m: float) -> None:
        if self._state != "RUNNING" or self._started_mono is None:
            return
        if (now_m - self._started_mono) >= self._duration_s:
            self._refresh_candidate_bed_locked(allow_preview=False)
            _checks, _tips, all_ok = self._evaluate_checks_locked()
            self._state = "PASSED" if all_ok else "FAILED"
            self._finished_mono = now_m
            self._finished_epoch = time.time()

    def _build_status_locked(self, now_m: float) -> dict[str, Any]:
        if self._started_mono is None:
            elapsed = 0.0
        elif self._finished_mono is not None:
            elapsed = max(0.0, min(self._duration_s, self._finished_mono - self._started_mono))
        else:
            elapsed = max(0.0, min(self._duration_s, now_m - self._started_mono))

        checks, tips, all_ok = self._evaluate_checks_locked()
        remaining = max(0.0, self._duration_s - elapsed) if self._state == "RUNNING" else 0.0
        progress_pct = round(100.0 * elapsed / self._duration_s, 1) if (self._started_mono is not None and self._duration_s > 0) else 0.0

        verdict_label = {
            "IDLE": "待执行装维自检",
            "RUNNING": f"双模活体自检中 ({remaining:.0f}s)",
            "PASSED": "装维自检通过 · K6 ≤1.5m 与床区几何已对齐",
            "FAILED": "装维自检未通过 · 请按建议调整机位或标定",
            "STOPPED": "自检已手动停止",
        }.get(self._state, self._state)

        active_roi = (
            self._candidate_bed_res.bed_roi
            if (self._auto_bed_enabled and self._candidate_bed_res is not None and self._candidate_bed_res.bed_roi is not None)
            else self._bed_roi
        )
        return {
            "device_id": self._device_id,
            "state": self._state,
            "active": self._state == "RUNNING",
            "passed": self._state == "PASSED",
            "all_checks_ok": all_ok,
            "verdict_label": verdict_label,
            "duration_s": round(self._duration_s, 1),
            "elapsed_s": round(elapsed, 1),
            "remaining_s": round(remaining, 1),
            "progress_pct": progress_pct,
            "auto_bed_enabled": self._auto_bed_enabled,
            "auto_bed": self._candidate_bed_res.to_dict() if self._candidate_bed_res is not None else None,
            "recommended_mount": RECOMMENDED_MOUNT_SPEC,
            "checks": checks,
            "adjustment_tips": tips if self._state != "PASSED" else [],
            "metrics": {
                "thermal_live_frames": self._thermal_live_ticks,
                "crc_pass_rate_pct": self._last_crc_rate_pct,
                "occluded_pct": self._last_occluded_pct,
                "bed_area_pct": round(100.0 * active_roi.area / TOTAL_PIXELS, 1) if active_roi else 0.0,
                "analytics_frames": self._analytics_ticks,
                "solo_in_bed_frames": self._solo_in_bed_ticks,
                "multi_person_frames": self._multi_person_ticks,
                "radar_fresh_samples": self._radar_fresh_ticks,
                "radar_in_bed_samples": self._radar_in_bed_ticks,
                "radar_valid_samples": self._radar_valid_samples,
                "radar_valid_duration_s": round(self._radar_valid_duration_s, 1),
                "latest_hr": self._latest_hr,
                "latest_br": self._latest_br,
            },
        }
