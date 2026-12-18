"""Unit tests for millimeter-wave radar vitals client, PII stripping, and thermal×radar dual-modal fusion."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from aiohttp.test_utils import AioHTTPTestCase

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from thermal_kit.analytics import (
    AnalyticsConfig,
    BedROI,
    DualModalFusionEngine,
    ThermalAnalyticsPipeline,
    evaluate_deterministic_compliance,
    render_compliance_report_html,
)
from thermal_kit.analytics.simulator import (
    DEFAULT_SCENARIO_BED,
    SimPerson,
    encode_spi_frame,
    render_synthetic_temp_frame,
)
from thermal_kit.protocol import HEADER_WORDS, HEIGHT, WIDTH, compute_pixel_crc16, parse_spi_frame
from thermal_kit.radar_client import (
    RadarConfig,
    RadarVitalsPoller,
    normalize_radar_sample,
    summarize_today_series,
)
from thermal_kit.server import ThermalDashboardApp

CN_TZ = timezone(timedelta(hours=8))


class TestRadarAndFusion(unittest.TestCase):
    def test_normalize_radar_sample_strips_pii_and_classifies_vitals(self) -> None:
        now = datetime(2026, 12, 15, 14, 15, 20, tzinfo=CN_TZ).timestamp()
        raw = {
            "device_id": "ASH01202",
            "account": "13800138000",
            "hr": 64.0,
            "br": 15.0,
            "tp": 0.0,
            "isBed": True,
            "sleepReport": None,
            "body_movement": 1,
            "created_at": "2026-12-15T14:15:18",
        }
        snap = normalize_radar_sample(raw, device_id="ASH01202", now_epoch=now, fresh_threshold_s=15.0)
        self.assertNotIn("account", snap)
        self.assertNotIn("13800138000", json.dumps(snap))
        self.assertTrue(snap["available"])
        self.assertTrue(snap["fresh"])
        self.assertFalse(snap["stale"])
        self.assertAlmostEqual(snap["age_s"], 2.0, places=1)
        self.assertEqual(snap["hr"], 64.0)
        self.assertEqual(snap["br"], 15.0)
        self.assertTrue(snap["is_bed"])
        self.assertEqual(snap["body_movement"], 1)
        self.assertTrue(snap["vital_signs_present"])
        self.assertIsNone(snap["vital_abnormal"])

        # Off-bed zero vitals
        raw_off = {**raw, "hr": 0.0, "br": 0.0, "isBed": False, "body_movement": 0}
        snap_off = normalize_radar_sample(raw_off, device_id="ASH01202", now_epoch=now)
        self.assertIsNone(snap_off["hr"])
        self.assertIsNone(snap_off["br"])
        self.assertFalse(snap_off["is_bed"])
        self.assertFalse(snap_off["vital_signs_present"])

        # Tachycardia alert
        raw_fast = {**raw, "hr": 124.0, "br": 16.0}
        snap_fast = normalize_radar_sample(raw_fast, device_id="ASH01202", now_epoch=now)
        self.assertEqual(snap_fast["vital_abnormal"], "TACHYCARDIA")

        # Stale reading (> 15s old)
        snap_stale = normalize_radar_sample(raw, device_id="ASH01202", now_epoch=now + 120.0, fresh_threshold_s=15.0)
        self.assertFalse(snap_stale["fresh"])
        self.assertTrue(snap_stale["stale"])
        self.assertFalse(snap_stale["vital_signs_present"])

    def test_summarize_today_series_stats_episodes_and_pii_free(self) -> None:
        base = datetime(2026, 12, 15, 12, 0, 0, tzinfo=CN_TZ)
        rows = []
        # Two genuine bed-exit episodes: 90s in-bed (45x2s) + 40s off-bed (20x2s) each
        pattern = [True] * 45 + [False] * 20 + [True] * 45 + [False] * 20
        for i, in_bed in enumerate(pattern):
            t = (base + timedelta(seconds=i * 2)).strftime("%Y-%m-%dT%H:%M:%S")
            rows.append(
                {
                    "account": "13800138000",
                    "isBed": in_bed,
                    "hr": 65.0 + (i % 5) if in_bed else 0.0,
                    "br": 14.0 + (i % 3) if in_bed else 0.0,
                    "body_movement": 1 if i in (3, 70) else 0,
                    "created_at": t,
                }
            )
        out = summarize_today_series(rows, max_points=20, window_minutes=60)
        self.assertNotIn("13800138000", json.dumps(out))
        s = out["summary"]
        self.assertEqual(s["total_samples"], 130)
        self.assertEqual(s["in_bed_samples"], 90)
        self.assertAlmostEqual(s["in_bed_pct"], 69.2, places=1)
        self.assertGreater(s["active_minutes"], 4.0)
        self.assertEqual(s["off_bed_episodes"], 2)
        self.assertEqual(s["movement_events"], 2)
        self.assertEqual(s["hr_min"], 65.0)
        self.assertEqual(s["hr_max"], 69.0)
        self.assertEqual(len(out["series"]), 20)

    def test_summarize_today_series_sorts_dedups_splits_gaps_and_debounces(self) -> None:
        base = datetime(2026, 12, 15, 12, 0, 0, tzinfo=CN_TZ)

        def mk(idx: int, bed: bool, mv: int = 0, ts_base: datetime = base) -> dict:
            return {
                "isBed": bed,
                "hr": 66.0 if bed else 0.0,
                "br": 14.0 if bed else 0.0,
                "body_movement": mv,
                "created_at": (ts_base + timedelta(seconds=idx * 2)).strftime("%Y-%m-%dT%H:%M:%S"),
            }

        # 1. Brief pass-throughs (<60s in-bed) and short dropouts (<30s off-bed) must yield 0 exits
        noisy_rows = (
            [mk(i, False) for i in range(20)]  # 40s off
            + [mk(20 + i, True) for i in range(15)]  # 30s brief pass-through (<60s)
            + [mk(35 + i, False) for i in range(20)]  # 40s off (resets partial in-bed)
            + [mk(55 + i, True) for i in range(45)]  # 90s stable in-bed
            + [mk(100 + i, False) for i in range(8)]  # 16s short dropout (<30s)
            + [mk(108 + i, True) for i in range(30)]  # 60s stable in-bed
        )
        # Cluster movement spikes: 5 consecutive frames 2s apart = 1 event; another 20s later = 2nd event
        for k in (56, 57, 58, 59, 60, 70):
            noisy_rows[k]["body_movement"] = 1

        # Add a duplicate timestamp and reverse order to ensure sort+dedup runs BEFORE state machine
        reversed_with_dup = list(reversed(noisy_rows)) + [dict(noisy_rows[10])]
        res_sorted = summarize_today_series(noisy_rows, window_minutes=0)
        res_shuffled = summarize_today_series(reversed_with_dup, window_minutes=0)
        self.assertEqual(res_shuffled["summary"], res_sorted["summary"])
        self.assertEqual(res_sorted["summary"]["off_bed_episodes"], 0)
        self.assertEqual(res_sorted["summary"]["movement_events"], 2)
        self.assertEqual(res_sorted["summary"]["raw_movement_samples"], 6)

        # 2. Telemetry gap (>60s, e.g. 55 minutes) splits session without fake bed exit or occupancy distortion
        gap_rows = [mk(i, True) for i in range(45)]  # 90s in-bed
        after_gap = base + timedelta(minutes=55)
        gap_rows += [mk(i, False, ts_base=after_gap) for i in range(20)]  # 40s off-bed after 55m gap
        res_gap = summarize_today_series(gap_rows, window_minutes=0)
        self.assertEqual(res_gap["summary"]["off_bed_episodes"], 0)
        self.assertLess(res_gap["summary"]["active_minutes"], 3.0)
        self.assertAlmostEqual(res_gap["summary"]["in_bed_pct"], 69.2, places=1)

    def test_fusion_anti_spoof_non_living_bed_heat(self) -> None:
        engine = DualModalFusionEngine(spoof_confirm_s=6.0)
        events = []

        def emit(**kwargs):
            events.append(kwargs)

        radar_empty = {
            "available": True,
            "fresh": True,
            "is_bed": False,
            "hr": None,
            "br": None,
            "body_movement": 0,
            "vital_signs_present": False,
            "vital_abnormal": None,
            "vital_abnormal_label": "",
        }
        # Thermal sees warm object in bed for 7 seconds while radar sees nothing
        res = {}
        for _ in range(7):
            res = engine.update(
                radar=radar_empty,
                bed_summary={"state": "IN_BED", "bed_calibrated": True},
                fall_summary={"state": "NORMAL"},
                ltc_summary={"fake_disability": {}, "fake_service": {}},
                person_count=1,
                disability_level="severe_bedridden",
                dt_s=1.0,
                emit_fn=emit,
            )
        self.assertTrue(res["spoof_suspected"])
        self.assertEqual(res["consistency"], "CONFLICT_NON_LIVING_BED")
        self.assertEqual(res["liveness_status"], "SUSPECT_NON_LIVING_HEAT")
        self.assertEqual(res["spoof_events_total"], 1)
        self.assertTrue(any(e["event_type"] == "FUSION_NON_LIVING_BED_HEAT" for e in events))

    def test_fusion_thick_blanket_occlusion_rescue_and_uncalibrated_assist(self) -> None:
        engine = DualModalFusionEngine(occlusion_rescue_event_s=2.0)
        events = []
        radar_live_bed = {
            "available": True,
            "fresh": True,
            "is_bed": True,
            "hr": 66.0,
            "br": 14.0,
            "body_movement": 0,
            "vital_signs_present": True,
            "vital_abnormal": None,
            "vital_abnormal_label": "",
        }
        # 1. Blanket occlusion: thermal EMPTY, radar confirms living in bed
        res = {}
        for _ in range(3):
            res = engine.update(
                radar=radar_live_bed,
                bed_summary={"state": "EMPTY", "bed_calibrated": True},
                fall_summary={"state": "NORMAL"},
                ltc_summary={"fake_disability": {}, "fake_service": {}},
                person_count=0,
                disability_level="severe_bedridden",
                dt_s=1.0,
                emit_fn=lambda **kw: events.append(kw),
            )
        self.assertEqual(res["fused_bed_state"], "IN_BED")
        self.assertEqual(res["bed_source"], "RADAR_OCCLUSION_RESCUE")
        self.assertEqual(res["consistency"], "RADAR_RESCUE_BLANKET")
        self.assertTrue(any(e["event_type"] == "FUSION_RADAR_BLANKET_RESCUE" for e in events))

        # 2. Uncalibrated bed ROI -> radar assists occupancy state
        res_uncal = engine.update(
            radar=radar_live_bed,
            bed_summary={"state": "NO_BED_ROI", "bed_calibrated": False},
            fall_summary={"state": "NORMAL"},
            ltc_summary={"fake_disability": {}, "fake_service": {}},
            person_count=0,
            disability_level="severe_bedridden",
            dt_s=1.0,
        )
        self.assertEqual(res_uncal["fused_bed_state"], "IN_BED")
        self.assertEqual(res_uncal["bed_source"], "RADAR_ASSIST")
        self.assertEqual(res_uncal["liveness_status"], "LIVING_VERIFIED")

    def test_fusion_corroborates_fall_fake_disability_and_live_service(self) -> None:
        engine = DualModalFusionEngine()
        radar_off = {
            "available": True,
            "fresh": True,
            "is_bed": False,
            "hr": None,
            "br": None,
            "body_movement": 0,
            "vital_signs_present": False,
            "vital_abnormal": None,
            "vital_abnormal_label": "",
        }
        res_off = engine.update(
            radar=radar_off,
            bed_summary={"state": "OUT_OF_BED", "bed_calibrated": True},
            fall_summary={"state": "FALL_CONFIRMED"},
            ltc_summary={"fake_disability": {"verdict": "SUSPECT_FAKE_DISABILITY"}, "fake_service": {}},
            person_count=1,
            disability_level="severe_bedridden",
            dt_s=1.0,
        )
        self.assertTrue(res_off["fall_radar_corroborated"])
        self.assertTrue(res_off["dual_fake_disability_boost"])
        self.assertEqual(res_off["consistency"], "DUAL_VERIFIED_OFF_BED")

        radar_in = {
            "available": True,
            "fresh": True,
            "is_bed": True,
            "hr": 68.0,
            "br": 15.0,
            "body_movement": 1,
            "vital_signs_present": True,
            "vital_abnormal": None,
            "vital_abnormal_label": "",
        }
        res_srv = engine.update(
            radar=radar_in,
            bed_summary={"state": "IN_BED", "bed_calibrated": True},
            fall_summary={"state": "NORMAL"},
            ltc_summary={"fake_disability": {}, "fake_service": {"active": True, "verdict": "IN_PROGRESS"}},
            person_count=2,
            disability_level="severe_bedridden",
            dt_s=1.0,
        )
        self.assertTrue(res_srv["dual_service_live_verified"])
        self.assertEqual(res_srv["consistency"], "DUAL_VERIFIED_IN_BED")

    def test_pipeline_and_compliance_html_with_dual_modal(self) -> None:
        cfg = AnalyticsConfig(bed_roi=BedROI(10, 50, 80, 110))
        pipe = ThermalAnalyticsPipeline(cfg)
        pixels = np.full((HEIGHT, WIDTH), int(round((22.0 + 273.15) * 10)), dtype=np.uint16)
        hdr = np.zeros(HEADER_WORDS, dtype=np.uint16)
        hdr[0] = 1
        hdr[1] = 33000
        hdr[2] = int(round((30.0 + 273.15) * 10))
        hdr[4] = 1000
        hdr[7] = compute_pixel_crc16(pixels)
        raw_bytes = hdr.astype(">u2").tobytes() + pixels.astype(">u2").tobytes()
        frame = parse_spi_frame(raw_bytes)
        radar = {
            "available": True,
            "fresh": True,
            "is_bed": True,
            "hr": 65.0,
            "br": 14.0,
            "body_movement": 0,
            "vital_signs_present": True,
            "vital_abnormal": None,
            "vital_abnormal_label": "",
            "today": {"in_bed_pct": 55.0, "off_bed_episodes": 2, "movement_events": 12},
        }
        res = pipe.process_frame(frame, dt_override_s=0.5, radar=radar)
        self.assertIn("fusion", res)
        self.assertEqual(res["fusion"]["fused_bed_state"], "IN_BED")

        report = evaluate_deterministic_compliance(
            scope_id="device:ASH01202",
            scope_name="ASH01202（实时测试）",
            config=cfg,
            integrity=pipe.integrity_summary(),
            bed_summary=pipe.bed.summary(),
            fall_summary={"state": "NORMAL", "confirmed_falls_total": 0},
            ltc_summary=pipe.ltc.summary(pipe.bed.summary()),
            events=pipe.recent_events(),
            profile_id="demo_quick",
        )
        report["dual_modal"] = {"radar": radar, "fusion": res["fusion"]}
        html = render_compliance_report_html(report)
        self.assertIn("热成像 × 毫米波雷达双模态生命体征核验", html)
        self.assertIn("65 bpm", html)

    def test_k6_adt6101_out_of_range_guard_and_verified_spoof(self) -> None:
        # 1. Production mode (require_range_verified_for_spoof=True): unverified K6 > 1.5m must NOT accuse heating pad
        engine = DualModalFusionEngine(spoof_confirm_s=4.0, require_range_verified_for_spoof=True)
        events = []
        radar_empty = {
            "available": True,
            "fresh": True,
            "is_bed": False,
            "hr": None,
            "br": None,
            "body_movement": 0,
            "vital_signs_present": False,
            "vital_abnormal": None,
            "vital_abnormal_label": "",
            "today": {"total_samples": 60, "in_bed_samples": 0, "in_bed_pct": 0.0, "hr_avg": None, "br_avg": None},
        }
        res = {}
        for _ in range(6):
            res = engine.update(
                radar=radar_empty,
                bed_summary={"state": "IN_BED", "bed_calibrated": True},
                fall_summary={"state": "NORMAL"},
                ltc_summary={"fake_disability": {}, "fake_service": {}},
                person_count=1,
                disability_level="severe_bedridden",
                dt_s=1.0,
                emit_fn=lambda **kw: events.append(kw),
            )
        self.assertFalse(res["spoof_suspected"])
        self.assertTrue(res["radar_suspected_out_of_range"])
        self.assertFalse(res["radar_range_verified"])
        self.assertEqual(res["fused_bed_state"], "IN_BED")
        self.assertEqual(res["consistency"], "RADAR_RANGE_UNVERIFIED")
        self.assertEqual(res["spoof_events_total"], 0)
        self.assertTrue(any(e["event_type"] == "FUSION_RADAR_RANGE_CHECK" for e in events))
        self.assertFalse(any(e["event_type"] == "FUSION_NON_LIVING_BED_HEAT" for e in events))

        # 2. Once K6 observes genuine live vitals (proving <=1.5m placement), spoof detection arms cleanly
        radar_live = {
            "available": True,
            "fresh": True,
            "is_bed": True,
            "hr": 68.0,
            "br": 15.0,
            "body_movement": 0,
            "vital_signs_present": True,
            "vital_abnormal": None,
            "vital_abnormal_label": "",
        }
        res_ok = engine.update(
            radar=radar_live,
            bed_summary={"state": "IN_BED", "bed_calibrated": True},
            fall_summary={"state": "NORMAL"},
            ltc_summary={"fake_disability": {}, "fake_service": {}},
            person_count=1,
            disability_level="severe_bedridden",
            dt_s=1.0,
        )
        self.assertTrue(res_ok["radar_range_verified"])
        self.assertFalse(res_ok["radar_suspected_out_of_range"])

        # Now if elder leaves and leaves a heating pad in bed -> spoof alarm DOES fire!
        for _ in range(5):
            res_spoof = engine.update(
                radar=radar_empty,
                bed_summary={"state": "IN_BED", "bed_calibrated": True},
                fall_summary={"state": "NORMAL"},
                ltc_summary={"fake_disability": {}, "fake_service": {}},
                person_count=1,
                disability_level="severe_bedridden",
                dt_s=1.0,
                emit_fn=lambda **kw: events.append(kw),
            )
        self.assertTrue(res_spoof["spoof_suspected"])
        self.assertEqual(res_spoof["consistency"], "CONFLICT_NON_LIVING_BED")
        self.assertTrue(any(e["event_type"] == "FUSION_NON_LIVING_BED_HEAT" for e in events))

    def test_k6_multi_person_suppresses_vital_noise_and_corroborates_care_motion(self) -> None:
        engine = DualModalFusionEngine(vital_abnormal_confirm_s=3.0, require_range_verified_for_spoof=True)
        events = []

        # Establish verified range first
        engine.update(
            radar={
                "available": True,
                "fresh": True,
                "is_bed": True,
                "hr": 66.0,
                "br": 14.0,
                "body_movement": 0,
                "vital_signs_present": True,
                "vital_abnormal": None,
                "vital_abnormal_label": "",
            },
            bed_summary={"state": "IN_BED", "bed_calibrated": True},
            fall_summary={"state": "NORMAL"},
            ltc_summary={"fake_disability": {}, "fake_service": {}},
            person_count=1,
            disability_level="severe_bedridden",
            dt_s=1.0,
        )

        # Caregiver leans over bed (person_count=2): noisy HR=135 spike + movement=1, HR/BR briefly noisy
        radar_noisy_care = {
            "available": True,
            "fresh": True,
            "is_bed": True,
            "hr": 135.0,
            "br": 32.0,
            "body_movement": 1,
            "vital_signs_present": False,  # Simulate brief HR/BR lock drop during active turning
            "vital_abnormal": "TACHYCARDIA",
            "vital_abnormal_label": "心率偏高 (135 bpm)",
        }
        res = {}
        for _ in range(5):
            res = engine.update(
                radar=radar_noisy_care,
                bed_summary={"state": "IN_BED", "bed_calibrated": True},
                fall_summary={"state": "NORMAL"},
                ltc_summary={"fake_disability": {}, "fake_service": {"active": False, "verdict": "VERIFIED_GENUINE"}},
                person_count=2,
                disability_level="severe_bedridden",
                dt_s=1.0,
                emit_fn=lambda **kw: events.append(kw),
            )
        self.assertTrue(res["vital_suppressed_multi_person"])
        self.assertIsNone(res["vital_abnormal"])
        self.assertEqual(res["vital_abnormal_label"], "")
        self.assertFalse(any(e["event_type"] == "FUSION_VITAL_ABNORMAL" for e in events))
        # Care motion still corroborates genuine bedside service even during brief HR/BR lock drop
        self.assertTrue(res["dual_service_live_verified"])
        self.assertGreaterEqual(res["dual_service_verified_s"], 5.0)

    def test_fusion_splits_uncalibrated_vs_stale_and_gates_daily_cue(self) -> None:
        engine = DualModalFusionEngine()
        radar_off = {
            "available": True,
            "fresh": True,
            "is_bed": False,
            "hr": None,
            "br": None,
            "body_movement": 0,
            "vital_signs_present": False,
            "vital_abnormal": None,
            "vital_abnormal_label": "",
            "today": {
                "total_samples": 1000,
                "active_minutes": 120.0,
                "off_bed_episodes": 10,
                "off_bed_pct": 60.0,
            },
        }
        # 1. Live thermal + NO_BED_ROI + empty room -> clean empty state, no "热像停滞", no daily fake-disability cue
        res_empty = engine.update(
            radar=radar_off,
            bed_summary={"state": "NO_BED_ROI", "bed_calibrated": False},
            fall_summary={"state": "NORMAL"},
            ltc_summary={"fake_disability": {}, "fake_service": {}},
            person_count=0,
            disability_level="severe_bedridden",
            dt_s=1.0,
            thermal_stale=False,
        )
        self.assertEqual(res_empty["fused_bed_state"], "EMPTY")
        self.assertEqual(res_empty["consistency"], "RADAR_EMPTY_LIVE")
        notes_empty = "\n".join(res_empty["evidence_notes"])
        self.assertNotIn("热像停滞", notes_empty)
        self.assertNotIn("当日雷达线索", notes_empty)

        # 2. Calibrated Bed ROI + sufficient active coverage + severe_bedridden -> emits daily cue
        res_cal = engine.update(
            radar=radar_off,
            bed_summary={"state": "EMPTY", "bed_calibrated": True},
            fall_summary={"state": "NORMAL"},
            ltc_summary={"fake_disability": {}, "fake_service": {}},
            person_count=0,
            disability_level="severe_bedridden",
            dt_s=1.0,
            thermal_stale=False,
        )
        notes_cal = "\n".join(res_cal["evidence_notes"])
        self.assertIn("当日雷达线索", notes_cal)
        self.assertIn("有效离床 10 次", notes_cal)

        # 3. Stale thermal stream -> explicitly mentions thermal stream pause, not uncalibrated Bed ROI
        res_stale = engine.update(
            radar=radar_off,
            bed_summary={"state": "EMPTY", "bed_calibrated": True},
            fall_summary={"state": "NORMAL"},
            ltc_summary={"fake_disability": {}, "fake_service": {}},
            person_count=0,
            disability_level="severe_bedridden",
            dt_s=1.0,
            thermal_stale=True,
        )
        notes_stale = "\n".join(res_stale["evidence_notes"])
        self.assertIn("热像流暂未更新", notes_stale)
        self.assertNotIn("未标定床区", notes_stale)

    def test_k6_br_quant_floor_debounce_and_read_only_guard(self) -> None:
        now = datetime(2026, 12, 16, 2, 0, 0, tzinfo=CN_TZ).timestamp()
        base_raw = {
            "device_id": "ASH01202",
            "hr": 64.0,
            "br": 7.0,
            "tp": 0.0,
            "isBed": True,
            "body_movement": 0,
            "created_at": "2026-12-16T02:00:00",
        }
        snap_floor = normalize_radar_sample(base_raw, device_id="ASH01202", now_epoch=now)
        self.assertTrue(snap_floor["br_at_quant_floor"])
        self.assertIsNone(snap_floor["vital_abnormal"])

        snap_true_low = normalize_radar_sample({**base_raw, "br": 6.0}, device_id="ASH01202", now_epoch=now)
        self.assertFalse(snap_true_low["br_at_quant_floor"])
        self.assertEqual(snap_true_low["vital_abnormal"], "BRADYPNEA")

        snap_normal = normalize_radar_sample({**base_raw, "br": 14.0}, device_id="ASH01202", now_epoch=now)
        self.assertFalse(snap_normal["br_at_quant_floor"])
        self.assertIsNone(snap_normal["vital_abnormal"])

        # 1. Duplicate timestamp (<3 distinct packets) even past 180s must NOT trigger BRADYPNEA
        engine = DualModalFusionEngine(br_floor_confirm_s=180.0, br_floor_min_samples=3, vital_abnormal_confirm_s=5.0)
        events = []
        for _ in range(4):
            res = engine.update(
                radar=snap_floor,
                bed_summary={"state": "IN_BED", "bed_calibrated": True},
                fall_summary={"state": "NORMAL"},
                ltc_summary={"fake_disability": {}, "fake_service": {}},
                person_count=1,
                disability_level="severe_bedridden",
                dt_s=50.0,
                emit_fn=lambda **kw: events.append(kw),
            )
            self.assertIsNone(res["vital_abnormal"])
        self.assertEqual(events, [])

        # 2. Reset cleanly on br >= 8, then verify 3 distinct samples totaling <180s stay quiet + mutate=False is read-only
        engine.update(
            radar=snap_normal,
            bed_summary={"state": "IN_BED", "bed_calibrated": True},
            fall_summary={"state": "NORMAL"},
            ltc_summary={"fake_disability": {}, "fake_service": {}},
            person_count=1,
            disability_level="severe_bedridden",
            dt_s=1.0,
        )
        self.assertEqual(engine._br_floor_streak_s, 0.0)
        self.assertEqual(engine._br_floor_samples, 0)

        for idx in range(3):
            s = normalize_radar_sample(
                {**base_raw, "created_at": f"2026-12-16T02:0{idx}:00"},
                device_id="ASH01202",
                now_epoch=now,
            )
            res_sub = engine.update(
                radar=s,
                bed_summary={"state": "IN_BED", "bed_calibrated": True},
                fall_summary={"state": "NORMAL"},
                ltc_summary={"fake_disability": {}, "fake_service": {}},
                person_count=1,
                disability_level="severe_bedridden",
                dt_s=50.0,
                emit_fn=lambda **kw: events.append(kw),
            )
            self.assertIsNone(res_sub["vital_abnormal"])

        # Read-only poll (mutate=False) must NOT advance floor timers
        s_ro = normalize_radar_sample(
            {**base_raw, "created_at": "2026-12-16T02:05:00"},
            device_id="ASH01202",
            now_epoch=now,
        )
        for _ in range(5):
            res_ro = engine.update(
                radar=s_ro,
                bed_summary={"state": "IN_BED", "bed_calibrated": True},
                fall_summary={"state": "NORMAL"},
                ltc_summary={"fake_disability": {}, "fake_service": {}},
                person_count=1,
                disability_level="severe_bedridden",
                dt_s=40.0,
                mutate=False,
            )
            self.assertIsNone(res_ro["vital_abnormal"])
        self.assertAlmostEqual(engine._br_floor_streak_s, 150.0, places=3)
        self.assertEqual(engine._br_floor_samples, 3)

        # 3. Crossing >=180s with >=3 distinct samples promotes cleanly to BRADYPNEA & emits FUSION_VITAL_ABNORMAL
        res_fire = engine.update(
            radar=s_ro,
            bed_summary={"state": "IN_BED", "bed_calibrated": True},
            fall_summary={"state": "NORMAL"},
            ltc_summary={"fake_disability": {}, "fake_service": {}},
            person_count=1,
            disability_level="severe_bedridden",
            dt_s=35.0,
            emit_fn=lambda **kw: events.append(kw),
        )
        self.assertEqual(res_fire["vital_abnormal"], "BRADYPNEA")
        self.assertIn("7 次/分", res_fire["vital_abnormal_label"])
        self.assertTrue(any(e["event_type"] == "FUSION_VITAL_ABNORMAL" for e in events))

        # 4. Returning to br >= 8.0 immediately clears counters and anomaly
        res_clr = engine.update(
            radar=snap_normal,
            bed_summary={"state": "IN_BED", "bed_calibrated": True},
            fall_summary={"state": "NORMAL"},
            ltc_summary={"fake_disability": {}, "fake_service": {}},
            person_count=1,
            disability_level="severe_bedridden",
            dt_s=1.0,
        )
        self.assertIsNone(res_clr["vital_abnormal"])
        self.assertEqual(engine._br_floor_streak_s, 0.0)
        self.assertEqual(engine._br_floor_samples, 0)


class TestRadarApiEndpoints(AioHTTPTestCase):
    async def get_application(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dashboard = ThermalDashboardApp(
            data_root=Path(self._tmp.name),
            default_device_id="ASH01202",
            auto_connect=False,
        )
        # Keep tests offline / deterministic with synthetic cached radar data
        self.dashboard.radar = RadarVitalsPoller(
            device_id="ASH01202",
            config=RadarConfig(enabled=False),
        )
        now_str = datetime.now(CN_TZ).strftime("%Y-%m-%dT%H:%M:%S")
        self.dashboard.radar._latest_raw = {
            "device_id": "ASH01202",
            "hr": 66.0,
            "br": 15.0,
            "tp": 0.0,
            "isBed": True,
            "body_movement": 0,
            "created_at": now_str,
        }
        self.dashboard.radar._latest_device = "ASH01202"
        return self.dashboard.create_web_app()

    async def tearDownAsync(self) -> None:
        await super().tearDownAsync()
        self._tmp.cleanup()

    async def test_status_and_radar_endpoints(self) -> None:
        r_status = await self.client.get("/api/status")
        self.assertEqual(r_status.status, 200)
        body = await r_status.json()
        self.assertIn("radar", body)
        self.assertTrue(body["radar"]["available"])
        self.assertEqual(body["radar"]["hr"], 66.0)
        self.assertNotIn("account", body["radar"])
        self.assertEqual(body["analytics"]["fusion"]["fused_bed_state"], "IN_BED")
        self.assertEqual(body["analytics"]["fusion"]["bed_source"], "RADAR_ASSIST")

        r_latest = await self.client.get("/api/radar/latest")
        self.assertEqual(r_latest.status, 200)
        latest = await r_latest.json()
        self.assertEqual(latest["device_id"], "ASH01202")
        self.assertEqual(latest["hr"], 66.0)

        r_today = await self.client.get("/api/radar/today?window=180")
        self.assertEqual(r_today.status, 200)
        today = await r_today.json()
        self.assertIn("summary", today)
        self.assertIn("series", today)

    async def test_status_endpoint_is_read_only_for_fusion_timers(self) -> None:
        # Calibrate Bed ROI, mark stream live, and feed frames with warm in-bed object while radar says off-bed
        self.dashboard.live_analytics.cfg.bed_roi = DEFAULT_SCENARIO_BED
        self.dashboard.live_analytics.cfg.bg_warmup_s = 0.0
        self.dashboard.stream.status = lambda: {"stream_state": "live", "cached_burst_only": False}
        now_str = datetime.now(CN_TZ).strftime("%Y-%m-%dT%H:%M:%S")
        self.dashboard.radar._latest_raw = {
            "device_id": "ASH01202",
            "hr": 0.0,
            "br": 0.0,
            "tp": 0.0,
            "isBed": False,
            "body_movement": 0,
            "created_at": now_str,
        }
        self.dashboard.radar._latest_device = "ASH01202"

        temp = render_synthetic_temp_frame(
            [SimPerson(cx=44.0, cy=78.0, posture="lying_h")],
            bed_roi=DEFAULT_SCENARIO_BED,
            include_ceiling_lamp=False,
        )
        res = {}
        for idx in range(5):
            raw = encode_spi_frame(temp, frame_counter=idx + 1, timestamp_ms=1000 + idx * 400)
            frame = parse_spi_frame(raw)
            res = self.dashboard.live_analytics.process_frame(
                frame,
                dt_override_s=0.4,
                radar=self.dashboard.radar.latest_snapshot(),
            )
        self.assertEqual(res["bed"]["state"], "IN_BED")
        streak_before = self.dashboard.live_analytics.fusion._non_living_streak_s
        self.assertGreater(streak_before, 0.0)
        self.assertLess(streak_before, self.dashboard.live_analytics.fusion.spoof_confirm_s)

        # Repeated /api/status polls must NOT advance spoof timers or cumulative counters
        for _ in range(10):
            r = await self.client.get("/api/status")
            self.assertEqual(r.status, 200)
            body = await r.json()
            fs = body["analytics"]["fusion"]
            self.assertFalse(fs["spoof_suspected"])
            self.assertAlmostEqual(fs["spoof_streak_s"], round(streak_before, 1), places=1)

        fusion = self.dashboard.live_analytics.fusion
        self.assertAlmostEqual(fusion._non_living_streak_s, streak_before, places=4)
        self.assertEqual(fusion.spoof_events_total, 0)
        self.assertEqual(fusion.dual_verified_in_bed_s, 0.0)
        self.assertEqual(fusion.dual_verified_off_bed_s, 0.0)


if __name__ == "__main__":
    unittest.main()
