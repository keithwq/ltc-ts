"""Thermal (MI1602 LWIR) x Millimeter-Wave Radar Dual-Modal Fusion Engine.

Combines MI1602 thermal scene perception (tracks, bed ROI occupancy, posture, fall, LTC 三假)
with AI Health Guardian millimeter-wave radar vitals (心率 HR, 呼吸 BR, 体动, 雷达在床 isBed):
  1. Living-in-bed anti-spoof verification: detects heated blankets / hot-water bottles / non-living
     warm objects impersonating a bedridden elder when thermal sees IN_BED but fresh radar detects
     no occupancy and no cardiopulmonary vitals.
  2. Thick-blanket / uncalibrated-bed radar rescue: preserves live IN_BED status when heavy bedding
     attenuates thermal radiation or when Bed ROI has not yet been calibrated.
  3. Dual-sensor consensus & LTC 三假 evidence enrichment: corroborates autonomous bed-exit (反假失能),
     living-patient bedside care (反假服务), and post-exit falls (跌倒守护), plus vital-sign abnormal alerts.
"""

from __future__ import annotations

from typing import Any


CONSISTENCY_LABELS: dict[str, str] = {
    "THERMAL_ONLY": "仅热成像模式（未接入毫米波雷达）",
    "RADAR_STALE": "毫米波雷达离线/历史数据（以热像为准）",
    "RADAR_IN_BED_LIVE": "毫米波雷达实时确认在床",
    "RADAR_OFF_BED_LIVE": "雷达辅助监测 · 当前未在床",
    "RADAR_EMPTY_LIVE": "视野无人 · 雷达未检出在床",
    "DUAL_VERIFIED_IN_BED": "热像×雷达双重确认活体在床",
    "DUAL_IN_BED_ACQUIRING": "热像×雷达在床一致（心肺体征收敛中）",
    "DUAL_VERIFIED_OFF_BED": "热像×雷达双重确认离床",
    "RADAR_RESCUE_BLANKET": "厚被遮挡热像 · 毫米波体征兜底确认在床",
    "BED_OCCUPIED_PLUS_VISITOR": "床上活体在床 + 室内有陪护/访客活动",
    "RADAR_NEAR_BED": "人员在床边雷达波束覆盖区内",
    "RADAR_RANGE_UNVERIFIED": "K6 雷达未校验/疑似超 1.5m 测距上限（已降级纯热像，豁免作弊误报）",
    "CONFLICT_NON_LIVING_BED": "疑似非活体热源（电热毯/热水袋）冒充在床",
    "CONFLICT_PENDING": "热像在床与雷达离床核验中…",
}

LIVENESS_LABELS: dict[str, str] = {
    "UNAVAILABLE": "未接入雷达",
    "RADAR_STALE": "雷达离线",
    "RADAR_RANGE_UNVERIFIED": "雷达待校验(≤1.5m)",
    "LIVING_VERIFIED": "活体体征已确认",
    "VITALS_ACQUIRING": "在床体征收敛中",
    "OFF_BED": "无在床体征",
    "SUSPECT_NON_LIVING_HEAT": "疑似非活体热源",
}


class DualModalFusionEngine:
    """Stateful cross-modal consistency, anti-spoof liveness, and LTC fusion evaluator.

    Tailored to MI1602 LWIR + K6 (K-6011-M / Andar ADT6101 60GHz, <=1.5m bedside sleep radar):
      - Range-verification anti-false-positive guard: avoids misclassifying an out-of-range
        (>1.5m) K6 radar as a heating-pad/hot-water-bottle spoof.
      - Multi-person beam-interference guard: suppresses noisy single-person HR/BR alerts when
        a caregiver/assessor leans into the 1.5m beam, while retaining body_movement as bedside
        care corroboration.
    """

    def __init__(
        self,
        *,
        spoof_confirm_s: float = 8.0,
        occlusion_rescue_event_s: float = 3.0,
        vital_abnormal_confirm_s: float = 5.0,
        br_floor_confirm_s: float = 180.0,
        br_floor_min_samples: int = 3,
        require_range_verified_for_spoof: bool = False,
        out_of_range_today_min_samples: int = 20,
    ) -> None:
        self.spoof_confirm_s = float(spoof_confirm_s)
        self.occlusion_rescue_event_s = float(occlusion_rescue_event_s)
        self.vital_abnormal_confirm_s = float(vital_abnormal_confirm_s)
        self.br_floor_confirm_s = float(br_floor_confirm_s)
        self.br_floor_min_samples = max(1, int(br_floor_min_samples))
        self.require_range_verified_for_spoof = bool(require_range_verified_for_spoof)
        self.out_of_range_today_min_samples = max(5, int(out_of_range_today_min_samples))
        self.reset()

    def reset(self) -> None:
        self._non_living_streak_s: float = 0.0
        self._non_living_alerted: bool = False
        self._occlusion_rescue_s: float = 0.0
        self._occlusion_event_emitted: bool = False
        self._vital_abnormal_streak_s: float = 0.0
        self._vital_abnormal_code: str | None = None
        self._vital_abnormal_alerted: bool = False
        self._br_floor_streak_s: float = 0.0
        self._br_floor_samples: int = 0
        self._br_floor_last_stamp: str | None = None
        self._radar_ever_verified_live: bool = False
        self._range_warn_emitted: bool = False

        self.spoof_events_total: int = 0
        self.dual_verified_in_bed_s: float = 0.0
        self.dual_verified_off_bed_s: float = 0.0
        self.radar_rescue_s: float = 0.0
        self.dual_service_verified_s: float = 0.0
        self.last_summary: dict[str, Any] = self._build_summary(
            mode="THERMAL_ONLY",
            fused_bed_state="NO_BED_ROI",
            thermal_bed_state="NO_BED_ROI",
            bed_source="THERMAL",
            consistency="THERMAL_ONLY",
            liveness_status="UNAVAILABLE",
            spoof_suspected=False,
            fall_radar_corroborated=False,
            dual_fake_disability_boost=False,
            dual_service_live_verified=False,
            radar=None,
            evidence_notes=[],
        )

    def mark_range_verified(self) -> None:
        """Mark K6 radar as verified within <=1.5m range (e.g. after installer self-check passes)."""
        self._radar_ever_verified_live = True

    def update(
        self,
        *,
        radar: dict[str, Any] | None,
        bed_summary: dict[str, Any],
        fall_summary: dict[str, Any],
        ltc_summary: dict[str, Any],
        person_count: int,
        disability_level: str,
        dt_s: float,
        emit_fn=None,
        thermal_stale: bool = False,
        mutate: bool = True,
    ) -> dict[str, Any]:
        """Fuse one thermal analytics tick with the latest millimeter-wave radar snapshot.

        When `mutate=False` (used by read-only `/api/status` polling), evaluates
        the current fusion state without advancing timers, emitting events, or
        overwriting `last_summary`.
        """
        thermal_bed = str(bed_summary.get("state") or "NO_BED_ROI")
        fall_state = str(fall_summary.get("state") or "NORMAL")

        if not radar or not radar.get("available"):
            if mutate:
                self._decay_timers(dt_s)
            summary = self._build_summary(
                mode="THERMAL_ONLY",
                fused_bed_state=thermal_bed,
                thermal_bed_state=thermal_bed,
                bed_source="THERMAL",
                consistency="THERMAL_ONLY",
                liveness_status="UNAVAILABLE",
                spoof_suspected=False,
                fall_radar_corroborated=False,
                dual_fake_disability_boost=False,
                dual_service_live_verified=False,
                radar=radar,
                evidence_notes=[],
                spoof_streak_s=self._non_living_streak_s,
            )
            if mutate:
                self.last_summary = summary
            return summary

        if not radar.get("fresh"):
            if mutate:
                self._decay_timers(dt_s)
            summary = self._build_summary(
                mode="RADAR_STALE",
                fused_bed_state=thermal_bed,
                thermal_bed_state=thermal_bed,
                bed_source="THERMAL",
                consistency="RADAR_STALE",
                liveness_status="RADAR_STALE",
                spoof_suspected=False,
                fall_radar_corroborated=False,
                dual_fake_disability_boost=False,
                dual_service_live_verified=False,
                radar=radar,
                evidence_notes=[],
                spoof_streak_s=self._non_living_streak_s,
            )
            if mutate:
                self.last_summary = summary
            return summary

        # Fresh millimeter-wave radar telemetry is online
        radar_is_bed = radar.get("is_bed")
        vitals_ok = bool(radar.get("vital_signs_present"))
        hr = radar.get("hr")
        br = radar.get("br")
        mv = radar.get("body_movement")
        abn_code = radar.get("vital_abnormal")
        abn_label = str(radar.get("vital_abnormal_label") or "")
        today = radar.get("today") if isinstance(radar.get("today"), dict) else None

        eff_dt = float(dt_s) if mutate else 0.0
        vital_code = self._vital_abnormal_code
        vital_streak = self._vital_abnormal_streak_s
        vital_alerted = self._vital_abnormal_alerted
        br_floor_streak = self._br_floor_streak_s
        br_floor_samples = self._br_floor_samples
        br_floor_last_stamp = self._br_floor_last_stamp
        non_living_streak = self._non_living_streak_s
        non_living_alerted = self._non_living_alerted
        occlusion_streak = self._occlusion_rescue_s
        occlusion_emitted = self._occlusion_event_emitted
        radar_ever_verified = self._radar_ever_verified_live
        range_warn_emitted = self._range_warn_emitted
        active_emit = emit_fn if mutate else None

        # Track whether this K6 (<=1.5m) radar has EVER confirmed living/in-bed telemetry.
        # Note: off_bed_episodes > 0 or off_bed_pct < 100.0 also proves the radar detected in-bed presence today.
        today_total = int(today.get("total_samples") or 0) if today else 0
        today_off_pct = today.get("off_bed_pct") if today else None
        today_had_live = bool(
            today
            and (
                int(today.get("in_bed_samples") or 0) > 0
                or float(today.get("in_bed_pct") or 0.0) > 0.0
                or int(today.get("off_bed_episodes") or 0) > 0
                or (today_off_pct is not None and float(today_off_pct) < 100.0 and today_total > 0)
                or today.get("hr_avg") is not None
                or today.get("br_avg") is not None
            )
        )
        if radar_is_bed is True or vitals_ok or today_had_live:
            radar_ever_verified = True

        radar_suspected_out_of_range = bool(
            not radar_ever_verified
            and (
                self.require_range_verified_for_spoof
                or (today_total >= self.out_of_range_today_min_samples and not today_had_live)
            )
        )

        mode = "RADAR_PRIMARY_THERMAL_STALE" if thermal_stale else "DUAL_MODAL_LIVE"
        fused_bed = thermal_bed
        bed_source = "THERMAL"
        consistency = "DUAL_VERIFIED_OFF_BED"
        liveness = "OFF_BED"
        spoof_suspected = False
        vital_suppressed_multi = False
        evidence_notes: list[str] = []

        # 1. Evaluate vital-sign abnormality duration
        # K6 (ADT6101) is a single-person <=1.5m sleep radar: when >=2 people are present
        # (caregiver/assessor near bed), beam overlap causes transient HR/BR noise -> suppress alerts!
        multi_person_live = (not thermal_stale) and (person_count >= 2)
        stamp_raw = radar.get("created_at")
        if isinstance(stamp_raw, str) and stamp_raw.strip():
            sample_stamp: str | None = stamp_raw.strip()
        elif radar.get("timestamp_epoch") is not None:
            sample_stamp = str(radar.get("timestamp_epoch"))
        else:
            sample_stamp = None
        br_at_floor = bool(radar.get("br_at_quant_floor")) or (
            vitals_ok and br is not None and 7.0 <= float(br) < 8.0 and radar_is_bed is not False
        )

        eff_abn_code = abn_code
        eff_abn_label = abn_label
        promoted_br_floor = False
        if multi_person_live:
            br_floor_streak = 0.0
            br_floor_samples = 0
            br_floor_last_stamp = None
            vital_streak = max(0.0, vital_streak - eff_dt)
            if vital_streak <= 0.0:
                vital_code = None
                vital_alerted = False
            if eff_abn_code:
                vital_suppressed_multi = True
                evidence_notes.append("多人在场近床干扰单人 60GHz 雷达波束，已自动屏蔽心肺异常误报")
        else:
            if br_at_floor and radar_is_bed is not False and not abn_code:
                if mutate:
                    br_floor_streak += eff_dt
                    if sample_stamp is None or sample_stamp != br_floor_last_stamp:
                        br_floor_samples += 1
                        br_floor_last_stamp = sample_stamp
                if br_floor_samples >= self.br_floor_min_samples and br_floor_streak >= self.br_floor_confirm_s:
                    eff_abn_code = "BRADYPNEA"
                    eff_abn_label = "呼吸持续触底偏慢 (7 次/分)"
                    promoted_br_floor = True
            else:
                br_floor_streak = 0.0
                br_floor_samples = 0
                br_floor_last_stamp = None

            if eff_abn_code:
                if vital_code == eff_abn_code:
                    vital_streak = max(vital_streak + eff_dt, br_floor_streak) if promoted_br_floor else (vital_streak + eff_dt)
                elif mutate:
                    vital_code = eff_abn_code
                    vital_streak = max(eff_dt, br_floor_streak) if promoted_br_floor else eff_dt
                    vital_alerted = False
                else:
                    vital_streak = max(vital_streak, br_floor_streak) if promoted_br_floor else 0.0
                if vital_streak >= self.vital_abnormal_confirm_s:
                    evidence_notes.append(f"雷达生命体征预警：{eff_abn_label}")
                    if not vital_alerted and active_emit is not None:
                        vital_alerted = True
                        active_emit(
                            category="fusion",
                            event_type="FUSION_VITAL_ABNORMAL",
                            severity="warn",
                            title=f"毫米波生命体征异常：{eff_abn_label}",
                            detail=f"设备毫米波雷达持续 {vital_streak:.1f}s 监测到 {eff_abn_label}（心率 {hr or '--'} bpm / 呼吸 {br or '--'} 次/分）",
                            metrics={"code": eff_abn_code, "hr": hr, "br": br, "duration_s": round(vital_streak, 1)},
                        )
            else:
                vital_code = None
                vital_streak = 0.0
                vital_alerted = False

        # 2. Cross-modal Bed Occupancy & Liveness Fusion
        if thermal_stale or thermal_bed == "NO_BED_ROI":
            non_living_streak = 0.0
            non_living_alerted = False
            occlusion_streak = 0.0
            occlusion_emitted = False
            bed_source = "RADAR_ASSIST"
            if radar_is_bed is True:
                fused_bed = "IN_BED"
                consistency = "RADAR_IN_BED_LIVE"
                liveness = "LIVING_VERIFIED" if vitals_ok else "VITALS_ACQUIRING"
                if thermal_stale:
                    evidence_notes.append(
                        f"热像流暂未更新，由雷达接管在床监测（心率 {hr:.0f} bpm · 呼吸 {br:.0f} 次/分）"
                        if (vitals_ok and hr and br)
                        else "热像流暂未更新，由雷达接管在床监测"
                    )
                else:
                    evidence_notes.append(
                        f"热像未标定床区，由雷达接管在床监测（心率 {hr:.0f} bpm · 呼吸 {br:.0f} 次/分）"
                        if (vitals_ok and hr and br)
                        else "热像未标定床区，雷达已检出在床（标定床区后启用双模核验）"
                    )
            else:
                liveness = "OFF_BED"
                if thermal_stale:
                    fused_bed = "OUT_OF_BED"
                    consistency = "RADAR_OFF_BED_LIVE"
                    evidence_notes.append("热像流暂未更新，当前由毫米波雷达接管")
                elif person_count == 0:
                    fused_bed = "EMPTY"
                    consistency = "RADAR_EMPTY_LIVE"
                    evidence_notes.append("热像尚未标定床区且视野无人；框选床区后启用双模核验")
                else:
                    fused_bed = "OUT_OF_BED"
                    consistency = "RADAR_OFF_BED_LIVE"
                    evidence_notes.append("热像尚未标定床区，当前由雷达接管（标定床区后启用双模核验）")

        elif thermal_bed in ("IN_BED", "BED_EDGE"):
            occlusion_streak = 0.0
            occlusion_emitted = False
            if radar_is_bed is True and vitals_ok:
                non_living_streak = 0.0
                non_living_alerted = False
                if mutate:
                    self.dual_verified_in_bed_s += eff_dt
                fused_bed = thermal_bed
                bed_source = "DUAL_CONSENSUS"
                consistency = "DUAL_VERIFIED_IN_BED"
                liveness = "LIVING_VERIFIED"
                evidence_notes.append(
                    f"热像在床 + 毫米波心肺体征同步确认（心率 {hr if hr is not None else '--'} bpm / 呼吸 {br if br is not None else '--'} 次/分）"
                )
            elif radar_is_bed is True:
                non_living_streak = max(0.0, non_living_streak - eff_dt * 0.5)
                fused_bed = thermal_bed
                bed_source = "DUAL_CONSENSUS"
                consistency = "DUAL_IN_BED_ACQUIRING"
                liveness = "VITALS_ACQUIRING"
            else:
                # Thermal sees a warm target in Bed ROI, but fresh radar sees NO bed occupancy & NO vitals
                if person_count <= 1 and not vitals_ok:
                    if radar_suspected_out_of_range:
                        # K6 (ADT6101) has a 1.5m effective range: never falsely accuse an elder of
                        # using a heating pad when this device's radar has never verified living vitals!
                        non_living_streak = 0.0
                        non_living_alerted = False
                        fused_bed = thermal_bed
                        bed_source = "THERMAL_RADAR_RANGE_UNVERIFIED"
                        consistency = "RADAR_RANGE_UNVERIFIED"
                        liveness = "RADAR_RANGE_UNVERIFIED"
                        evidence_notes.append(
                            "K6 毫米波雷达尚未采集到有效在床心肺体征（疑似安装距床 >1.5 米或未对准床面），已降级纯热像判定并豁免非活体作弊告警"
                        )
                        if not range_warn_emitted and active_emit is not None:
                            range_warn_emitted = True
                            active_emit(
                                category="fusion",
                                event_type="FUSION_RADAR_RANGE_CHECK",
                                severity="warn",
                                title="提示：核查 K6 毫米波雷达安装距离（≤1.5米）",
                                detail="热成像床区持续有人，但 K6 雷达尚未检出过有效活体心肺；为防止超距误判电热毯作弊，已自动降级为纯热像模式",
                                metrics={"today_samples": today_total},
                            )
                    else:
                        non_living_streak += eff_dt
                        if non_living_streak >= self.spoof_confirm_s:
                            spoof_suspected = True
                            fused_bed = "EMPTY"
                            bed_source = "DUAL_CONFLICT"
                            consistency = "CONFLICT_NON_LIVING_BED"
                            liveness = "SUSPECT_NON_LIVING_HEAT"
                            evidence_notes.append(
                                f"热成像床区持续有热源，但毫米波雷达连续 {non_living_streak:.1f}s 无在床及心肺信号（疑似电热毯/热水袋冒充在床）"
                            )
                            if not non_living_alerted:
                                non_living_alerted = True
                                if mutate:
                                    self.spoof_events_total += 1
                                if active_emit is not None:
                                    active_emit(
                                        category="fusion",
                                        event_type="FUSION_NON_LIVING_BED_HEAT",
                                        severity="critical",
                                        title="⚠ 疑似非活体热源冒充在床",
                                        detail=(
                                            f"热成像床区持续检出温热目标，但毫米波雷达连续 {non_living_streak:.1f}s "
                                            f"无在床占用且无心率/呼吸体征，疑似电热毯、热水袋或暖宝宝干扰/作弊"
                                        ),
                                        metrics={"non_living_streak_s": round(non_living_streak, 1)},
                                    )
                        else:
                            fused_bed = thermal_bed
                            bed_source = "DUAL_VERIFYING"
                            consistency = "CONFLICT_PENDING"
                            liveness = "OFF_BED"
                else:
                    non_living_streak = max(0.0, non_living_streak - eff_dt)
                    fused_bed = thermal_bed
                    bed_source = "THERMAL"
                    consistency = "RADAR_NEAR_BED"
                    liveness = "LIVING_VERIFIED" if vitals_ok else "OFF_BED"

        elif thermal_bed == "EMPTY":
            non_living_streak = 0.0
            non_living_alerted = False
            if radar_is_bed is True and vitals_ok:
                # Thick duvet / winter blanket shielding LWIR heat -> radar rescues true IN_BED state
                occlusion_streak += eff_dt
                if mutate:
                    self.radar_rescue_s += eff_dt
                fused_bed = "IN_BED"
                bed_source = "RADAR_OCCLUSION_RESCUE"
                consistency = "RADAR_RESCUE_BLANKET"
                liveness = "LIVING_VERIFIED"
                evidence_notes.append(
                    f"热像被厚被/遮挡未见明显热源，但毫米波雷达确认活体在床（心率 {hr if hr is not None else '--'} bpm · 呼吸 {br if br is not None else '--'} 次/分）"
                )
                if occlusion_streak >= self.occlusion_rescue_event_s and not occlusion_emitted:
                    occlusion_emitted = True
                    if active_emit is not None:
                        active_emit(
                            category="fusion",
                            event_type="FUSION_RADAR_BLANKET_RESCUE",
                            severity="info",
                            title="厚被遮挡 · 雷达生命体征兜底确认在床",
                            detail=f"热成像未检出人体轮廓，但毫米波雷达连续 {occlusion_streak:.1f}s 监测到在床心肺体征（HR {hr} / BR {br}），已豁免空房误报",
                            metrics={"hr": hr, "br": br, "rescue_s": round(occlusion_streak, 1)},
                        )
            else:
                occlusion_streak = 0.0
                occlusion_emitted = False
                if mutate:
                    self.dual_verified_off_bed_s += eff_dt
                fused_bed = "EMPTY"
                bed_source = "DUAL_CONSENSUS"
                consistency = "DUAL_VERIFIED_OFF_BED"
                liveness = "OFF_BED"

        else:  # thermal_bed == "OUT_OF_BED"
            non_living_streak = 0.0
            non_living_alerted = False
            occlusion_streak = 0.0
            occlusion_emitted = False
            if radar_is_bed is False:
                if mutate:
                    self.dual_verified_off_bed_s += eff_dt
                fused_bed = "OUT_OF_BED"
                bed_source = "DUAL_CONSENSUS"
                consistency = "DUAL_VERIFIED_OFF_BED"
                liveness = "OFF_BED"
            elif person_count >= 2:
                fused_bed = "IN_BED"
                bed_source = "DUAL_MULTI_PERSON"
                consistency = "BED_OCCUPIED_PLUS_VISITOR"
                liveness = "LIVING_VERIFIED" if vitals_ok else "VITALS_ACQUIRING"
            else:
                fused_bed = "OUT_OF_BED"
                bed_source = "THERMAL_WITH_RADAR_NEAR"
                consistency = "RADAR_NEAR_BED"
                liveness = "LIVING_VERIFIED" if vitals_ok else "VITALS_ACQUIRING"

        # 3. Corroborate Fall & LTC 三假 (Fake Disability / Fake Service)
        fall_radar_corroborated = bool(
            fall_state in ("FALL_SUSPECTED", "FALL_CONFIRMED") and radar_is_bed is False
        )
        if fall_radar_corroborated:
            evidence_notes.append("跌倒双源印证：热像跌倒告警且毫米波雷达同步确认已离床")

        fd = ltc_summary.get("fake_disability") or {}
        dual_fake_disability_boost = bool(
            disability_level == "severe_bedridden"
            and radar_is_bed is False
            and (
                fd.get("verdict") == "SUSPECT_FAKE_DISABILITY"
                or (not thermal_stale and thermal_bed == "OUT_OF_BED" and person_count == 1)
            )
        )
        if dual_fake_disability_boost:
            evidence_notes.append("反假失能双源印证：热像监测单人离床活动 + 毫米波雷达同步确认床位空置")

        fs = ltc_summary.get("fake_service") or {}
        service_active_or_ok = bool(
            fs.get("active") or fs.get("verdict") in ("IN_PROGRESS", "VERIFIED_GENUINE", "VERIFIED_REAL_SERVICE")
        )
        has_care_motion = bool(mv is not None and mv > 0)
        dual_service_live_verified = bool(
            not thermal_stale
            and person_count >= 2
            and radar_is_bed is True
            and (vitals_ok or (has_care_motion and radar_ever_verified))
            and service_active_or_ok
        )
        if dual_service_live_verified:
            if mutate:
                self.dual_service_verified_s += eff_dt
            mv_txt = "且检出体动交互" if has_care_motion else ""
            vital_txt = "床上活体体征有效" if vitals_ok else "床位体动交互活跃"
            evidence_notes.append(f"反假服务双源印证：{vital_txt} + 热像见护理员在场{mv_txt}")

        # Add daily radar off-bed summary cue only when Bed ROI is calibrated, radar range verified, and coverage sufficient
        bed_calibrated = bool(bed_summary.get("bed_calibrated")) or (thermal_bed != "NO_BED_ROI")
        if bed_calibrated and today and radar_ever_verified:
            total_samples = int(today.get("total_samples") or 0)
            active_min = float(
                today.get("active_minutes")
                if today.get("active_minutes") is not None
                else (today.get("span_minutes") or 0.0)
            )
            off_eps = int(today.get("off_bed_episodes") or 0)
            off_pct = float(today.get("off_bed_pct") or 0.0)
            if (
                total_samples >= 180
                and active_min >= 30.0
                and disability_level == "severe_bedridden"
                and off_eps >= 3
                and off_pct >= 25.0
            ):
                evidence_notes.append(
                    f"当日雷达线索：有效离床 {off_eps} 次、离床占比 {off_pct:.1f}%（建议结合热像核查自主离床能力）"
                )

        if mutate:
            self._vital_abnormal_code = vital_code
            self._vital_abnormal_streak_s = vital_streak
            self._vital_abnormal_alerted = vital_alerted
            self._br_floor_streak_s = br_floor_streak
            self._br_floor_samples = br_floor_samples
            self._br_floor_last_stamp = br_floor_last_stamp
            self._non_living_streak_s = non_living_streak
            self._non_living_alerted = non_living_alerted
            self._occlusion_rescue_s = occlusion_streak
            self._occlusion_event_emitted = occlusion_emitted
            self._radar_ever_verified_live = radar_ever_verified
            self._range_warn_emitted = range_warn_emitted

        summary = self._build_summary(
            mode=mode,
            fused_bed_state=fused_bed,
            thermal_bed_state=thermal_bed,
            bed_source=bed_source,
            consistency=consistency,
            liveness_status=liveness,
            spoof_suspected=spoof_suspected,
            fall_radar_corroborated=fall_radar_corroborated,
            dual_fake_disability_boost=dual_fake_disability_boost,
            dual_service_live_verified=dual_service_live_verified,
            radar=radar,
            evidence_notes=evidence_notes,
            spoof_streak_s=non_living_streak,
            vital_suppressed_multi=vital_suppressed_multi,
            vital_abnormal=None if vital_suppressed_multi else eff_abn_code,
            vital_abnormal_label="" if vital_suppressed_multi else eff_abn_label,
            radar_range_verified=radar_ever_verified,
            radar_suspected_out_of_range=radar_suspected_out_of_range,
        )
        if mutate:
            self.last_summary = summary
        return summary

    def _decay_timers(self, dt_s: float) -> None:
        self._non_living_streak_s = max(0.0, self._non_living_streak_s - dt_s)
        self._occlusion_rescue_s = max(0.0, self._occlusion_rescue_s - dt_s)
        self._vital_abnormal_streak_s = max(0.0, self._vital_abnormal_streak_s - dt_s)
        self._br_floor_streak_s = max(0.0, self._br_floor_streak_s - dt_s)
        if self._non_living_streak_s <= 0.0:
            self._non_living_alerted = False
        if self._occlusion_rescue_s <= 0.0:
            self._occlusion_event_emitted = False
        if self._vital_abnormal_streak_s <= 0.0:
            self._vital_abnormal_alerted = False
        if self._br_floor_streak_s <= 0.0:
            self._br_floor_samples = 0
            self._br_floor_last_stamp = None

    def _build_summary(
        self,
        *,
        mode: str,
        fused_bed_state: str,
        thermal_bed_state: str,
        bed_source: str,
        consistency: str,
        liveness_status: str,
        spoof_suspected: bool,
        fall_radar_corroborated: bool,
        dual_fake_disability_boost: bool,
        dual_service_live_verified: bool,
        radar: dict[str, Any] | None,
        evidence_notes: list[str],
        spoof_streak_s: float | None = None,
        vital_suppressed_multi: bool = False,
        vital_abnormal: str | None = None,
        vital_abnormal_label: str = "",
        radar_range_verified: bool | None = None,
        radar_suspected_out_of_range: bool = False,
    ) -> dict[str, Any]:
        suppress_vitals = bool(vital_suppressed_multi)
        resolved_abn = vital_abnormal if vital_abnormal is not None else (
            radar.get("vital_abnormal") if (radar and radar.get("fresh")) else None
        )
        resolved_abn_label = (
            vital_abnormal_label
            if vital_abnormal is not None
            else (radar.get("vital_abnormal_label", "") if (radar and radar.get("fresh")) else "")
        )
        return {
            "mode": mode,
            "fused_bed_state": fused_bed_state,
            "thermal_bed_state": thermal_bed_state,
            "bed_source": bed_source,
            "consistency": consistency,
            "consistency_label": CONSISTENCY_LABELS.get(consistency, consistency),
            "liveness_status": liveness_status,
            "liveness_label": LIVENESS_LABELS.get(liveness_status, liveness_status),
            "spoof_suspected": spoof_suspected,
            "spoof_streak_s": round(self._non_living_streak_s if spoof_streak_s is None else spoof_streak_s, 1),
            "spoof_events_total": self.spoof_events_total,
            "fall_radar_corroborated": fall_radar_corroborated,
            "dual_fake_disability_boost": dual_fake_disability_boost,
            "dual_service_live_verified": dual_service_live_verified,
            "dual_verified_in_bed_s": round(self.dual_verified_in_bed_s, 1),
            "dual_verified_off_bed_s": round(self.dual_verified_off_bed_s, 1),
            "radar_rescue_s": round(self.radar_rescue_s, 1),
            "dual_service_verified_s": round(self.dual_service_verified_s, 1),
            "radar_fresh": bool(radar and radar.get("fresh")),
            "radar_range_verified": (
                self._radar_ever_verified_live if radar_range_verified is None else bool(radar_range_verified)
            ),
            "radar_suspected_out_of_range": bool(radar_suspected_out_of_range),
            "vital_suppressed_multi_person": suppress_vitals,
            "vital_abnormal": None if suppress_vitals else resolved_abn,
            "vital_abnormal_label": "" if suppress_vitals else resolved_abn_label,
            "evidence_notes": evidence_notes[:4],
        }
