"""Unit & HTTP API tests for dual-modal 30s installation live self-check."""

from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from aiohttp.test_utils import AioHTTPTestCase

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thermal_kit.analytics import AnalyticsConfig, BedROI, InstallationSelfCheckManager
from thermal_kit.analytics.simulator import (
    DEFAULT_SCENARIO_BED,
    SimPerson,
    encode_spi_frame,
    render_synthetic_temp_frame,
)
from thermal_kit.protocol import HEIGHT, WIDTH, parse_spi_frame
from thermal_kit.radar_client import RadarConfig, RadarVitalsPoller
from thermal_kit.server import ThermalDashboardApp

CN_TZ = timezone(timedelta(hours=8))


def _good_bed_roi() -> BedROI:
    # 81 x 71 = 5751 px out of 19200 (~30.0%), squarely inside 8%..85%
    return BedROI(20, 20, 100, 90)


class TestInstallationSelfCheckManager(unittest.TestCase):
    def test_install_check_four_gates_pass_and_manual_stop(self) -> None:
        mgr = InstallationSelfCheckManager("ASH01202")
        cfg = AnalyticsConfig(bed_roi=_good_bed_roi())
        t0 = 1000.0
        st0 = mgr.start(
            "ASH01202",
            duration_s=10.0,
            baseline_integrity={
                "total_frames": 100,
                "crc_verified_frames": 100,
                "crc_ok_frames": 100,
                "occluded_frames": 20,
            },
            stream_status={"stream_state": "live", "cached_burst_only": False, "crc_errors": 0},
            config=cfg,
            now_mono=t0,
        )
        self.assertEqual(st0["state"], "RUNNING")
        self.assertTrue(st0["active"])

        # Feed 6 good thermal frames + 3 distinct radar packets over 10.5s
        out = st0
        for i in range(6):
            radar = {
                "available": True,
                "fresh": True,
                "is_bed": True,
                "hr": 65.0,
                "br": 15.0,
                "created_at": f"2026-12-16T10:00:{i * 2:02d}",
            }
            out = mgr.observe(
                stream_status={"stream_state": "live", "cached_burst_only": False, "crc_errors": 0},
                integrity={
                    "total_frames": 101 + i,
                    "crc_verified_frames": 101 + i,
                    "crc_ok_frames": 101 + i,
                    "occluded_frames": 20,  # Baseline already had 20; 0 new occluded frames
                },
                analytics_res={"enabled": True, "person_count": 1, "bed": {"state": "IN_BED"}},
                radar_snap=radar,
                config=cfg,
                now_mono=t0 + 2.1 * i,  # ends at t0 + 10.5 >= duration_s(10.0)
            )
        self.assertEqual(out["state"], "PASSED")
        self.assertTrue(out["passed"])
        self.assertFalse(out["active"])
        self.assertEqual(out["adjustment_tips"], [])
        checks = {c["id"]: c for c in out["checks"]}
        for cid in ("C1_THERMAL_LINK", "C2_BED_ROI_GEOMETRY", "C3_THERMAL_IN_BED_LOCK", "C4_K6_RADAR_VITALS"):
            self.assertEqual(checks[cid]["status"], "PASS", f"Expected PASS for {cid}: {checks[cid]}")
            self.assertTrue(checks[cid]["passed"])

        # Start another run and verify manual stop()
        mgr.start("ASH01202", duration_s=30.0, config=cfg, now_mono=t0 + 20.0)
        stopped = mgr.stop(now_mono=t0 + 24.0)
        self.assertEqual(stopped["state"], "STOPPED")
        self.assertFalse(stopped["active"])

    def test_install_check_bed_roi_missing_and_too_small_fails_c2(self) -> None:
        # 1. Missing BedROI -> C2 fails
        mgr = InstallationSelfCheckManager("ASH01202")
        t0 = 2000.0
        mgr.start("ASH01202", duration_s=5.0, config=AnalyticsConfig(bed_roi=None), now_mono=t0)
        out = {}
        for i in range(6):
            out = mgr.observe(
                stream_status={"stream_state": "live", "cached_burst_only": False},
                integrity={"crc_pass_rate_pct": 100.0, "occluded_pct": 0.0},
                analytics_res={"enabled": True, "person_count": 1, "bed": {"state": "NO_BED_ROI"}},
                radar_snap={"available": True, "fresh": True, "is_bed": True, "hr": 68.0, "br": 14.0, "created_at": f"t{i}"},
                now_mono=t0 + i * 1.1,
            )
        self.assertEqual(out["state"], "FAILED")
        checks = {c["id"]: c for c in out["checks"]}
        self.assertEqual(checks["C2_BED_ROI_GEOMETRY"]["status"], "FAIL")
        self.assertIn("标定床区", "\n".join(out["adjustment_tips"]))

        # 2. Tiny BedROI (11x11 = 121 px = 0.6% < 8%) -> C2 fails with geometry/pitch hint
        mgr_small = InstallationSelfCheckManager("ASH01202")
        cfg_small = AnalyticsConfig(bed_roi=BedROI(10, 10, 20, 20))
        mgr_small.start("ASH01202", duration_s=5.0, config=cfg_small, now_mono=t0)
        for i in range(6):
            out = mgr_small.observe(
                stream_status={"stream_state": "live", "cached_burst_only": False},
                integrity={"crc_pass_rate_pct": 100.0, "occluded_pct": 0.0},
                analytics_res={"enabled": True, "person_count": 1, "bed": {"state": "IN_BED"}},
                radar_snap={"available": True, "fresh": True, "is_bed": True, "hr": 68.0, "br": 14.0, "created_at": f"s{i}"},
                config=cfg_small,
                now_mono=t0 + i * 1.1,
            )
        self.assertEqual(out["state"], "FAILED")
        checks_s = {c["id"]: c for c in out["checks"]}
        self.assertEqual(checks_s["C2_BED_ROI_GEOMETRY"]["status"], "FAIL")
        tips_txt = "\n".join(out["adjustment_tips"])
        self.assertIn("<8%", tips_txt)
        self.assertIn("50°~55°", tips_txt)

    def test_install_check_multi_person_fails_c3_with_beam_tip(self) -> None:
        mgr = InstallationSelfCheckManager("ASH01202")
        cfg = AnalyticsConfig(bed_roi=_good_bed_roi())
        t0 = 3000.0
        mgr.start("ASH01202", duration_s=5.0, config=cfg, now_mono=t0)
        out = {}
        for i in range(6):
            out = mgr.observe(
                stream_status={"stream_state": "live", "cached_burst_only": False},
                integrity={"crc_pass_rate_pct": 100.0, "occluded_pct": 0.0},
                analytics_res={"enabled": True, "person_count": 2, "bed": {"state": "IN_BED"}},
                radar_snap={"available": True, "fresh": True, "is_bed": True, "hr": 70.0, "br": 16.0, "created_at": f"m{i}"},
                config=cfg,
                now_mono=t0 + i * 1.1,
            )
        self.assertEqual(out["state"], "FAILED")
        checks = {c["id"]: c for c in out["checks"]}
        self.assertEqual(checks["C3_THERMAL_IN_BED_LOCK"]["status"], "FAIL")
        self.assertIn("避免多人干扰 K6 60GHz 单人波束", "\n".join(out["adjustment_tips"]))

    def test_install_check_c3_pass_but_c4_fail_emits_geometry_guidance(self) -> None:
        mgr = InstallationSelfCheckManager("ASH01202")
        cfg = AnalyticsConfig(bed_roi=_good_bed_roi())
        t0 = 4000.0
        mgr.start("ASH01202", duration_s=5.0, config=cfg, now_mono=t0)
        out = {}
        for i in range(6):
            out = mgr.observe(
                stream_status={"stream_state": "live", "cached_burst_only": False},
                integrity={"crc_pass_rate_pct": 100.0, "occluded_pct": 0.0},
                analytics_res={"enabled": True, "person_count": 1, "bed": {"state": "IN_BED"}},
                radar_snap={
                    "available": True,
                    "fresh": True,
                    "is_bed": False,
                    "hr": None,
                    "br": None,
                    "created_at": f"g{i}",
                },
                config=cfg,
                now_mono=t0 + i * 1.1,
            )
        self.assertEqual(out["state"], "FAILED")
        checks = {c["id"]: c for c in out["checks"]}
        self.assertEqual(checks["C1_THERMAL_LINK"]["status"], "PASS")
        self.assertEqual(checks["C2_BED_ROI_GEOMETRY"]["status"], "PASS")
        self.assertEqual(checks["C3_THERMAL_IN_BED_LOCK"]["status"], "PASS")
        self.assertEqual(checks["C4_K6_RADAR_VITALS"]["status"], "FAIL")
        tips_txt = "\n".join(out["adjustment_tips"])
        self.assertIn("≤1.5m", tips_txt)
        self.assertIn("水平内旋 ~50°", tips_txt)

    def test_install_check_auto_bed_converges_without_precalibrated_roi(self) -> None:
        mgr = InstallationSelfCheckManager("ASH01202")
        cfg = AnalyticsConfig(mount_mode="side_angled", bed_roi=None)
        t0 = 5000.0
        st0 = mgr.start("ASH01202", duration_s=5.0, config=cfg, now_mono=t0)
        self.assertTrue(st0["auto_bed_enabled"])

        yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
        human_mask = ((xx - 64.0) / 22.0) ** 2 + ((yy - 72.0) / 10.0) ** 2 <= 1.0
        t_med = np.full((HEIGHT, WIDTH), 20.0, dtype=np.float32)
        t_med[human_mask] = 32.0
        track = {
            "id": 1,
            "bbox": [42, 62, 86, 82],
            "cx": 64.0,
            "cy": 72.0,
            "speed_px_s": 0.4,
            "aspect_ratio": 2.1,
            "orientation_deg": 84.0,
            "max_temp_c": 34.0,
        }

        out = st0
        for i in range(15):
            out = mgr.observe(
                stream_status={"stream_state": "live", "cached_burst_only": False, "crc_errors": 0},
                integrity={"crc_pass_rate_pct": 100.0, "occluded_pct": 0.0},
                analytics_res={
                    "enabled": True,
                    "person_count": 1,
                    "ambient_c": 20.0,
                    "dt_s": 0.4,
                    "tracks": [track],
                    "bed": {"state": "NO_BED_ROI"},
                },
                radar_snap={
                    "available": True,
                    "fresh": True,
                    "is_bed": True,
                    "hr": 68.0,
                    "br": 14.0,
                    "created_at": f"ab{i}",
                },
                config=cfg,
                human_mask=human_mask,
                t_med=t_med,
                now_mono=t0 + i * 0.4,
            )
        self.assertEqual(out["state"], "PASSED")
        self.assertTrue(out["auto_bed_enabled"])
        self.assertIsNotNone(out["auto_bed"])
        self.assertTrue(out["auto_bed"]["ok"])
        self.assertEqual(out["auto_bed"]["bed_roi"]["source"], "auto_install_check")
        self.assertGreaterEqual(out["auto_bed"]["bed_area_pct"], 8.0)
        self.assertLessEqual(out["auto_bed"]["bed_area_pct"], 85.0)
        checks = {c["id"]: c for c in out["checks"]}
        self.assertEqual(checks["C2_BED_ROI_GEOMETRY"]["status"], "PASS")
        self.assertEqual(checks["C3_THERMAL_IN_BED_LOCK"]["status"], "PASS")
        self.assertEqual(checks["C4_K6_RADAR_VITALS"]["status"], "PASS")

    def test_install_check_auto_bed_misaligned_radar_still_diagnoses_c2_c3_and_fails_c4(self) -> None:
        mgr = InstallationSelfCheckManager("ASH01202")
        cfg = AnalyticsConfig(mount_mode="side_angled", bed_roi=None)
        t0 = 6000.0
        mgr.start("ASH01202", duration_s=5.0, config=cfg, now_mono=t0)

        yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
        human_mask = ((xx - 64.0) / 22.0) ** 2 + ((yy - 72.0) / 10.0) ** 2 <= 1.0
        t_med = np.full((HEIGHT, WIDTH), 20.0, dtype=np.float32)
        t_med[human_mask] = 32.0
        track = {
            "id": 1,
            "bbox": [42, 62, 86, 82],
            "cx": 64.0,
            "cy": 72.0,
            "speed_px_s": 0.4,
            "aspect_ratio": 2.1,
            "orientation_deg": 84.0,
            "max_temp_c": 34.0,
        }

        out = {}
        for i in range(15):
            out = mgr.observe(
                stream_status={"stream_state": "live", "cached_burst_only": False, "crc_errors": 0},
                integrity={"crc_pass_rate_pct": 100.0, "occluded_pct": 0.0},
                analytics_res={
                    "enabled": True,
                    "person_count": 1,
                    "ambient_c": 20.0,
                    "dt_s": 0.4,
                    "tracks": [track],
                    "bed": {"state": "NO_BED_ROI"},
                },
                radar_snap={
                    "available": True,
                    "fresh": True,
                    "is_bed": False,
                    "hr": None,
                    "br": None,
                    "created_at": f"mr{i}",
                },
                config=cfg,
                human_mask=human_mask,
                t_med=t_med,
                now_mono=t0 + i * 0.4,
            )
        self.assertEqual(out["state"], "FAILED")
        self.assertTrue(out["auto_bed"]["ok"])
        checks = {c["id"]: c for c in out["checks"]}
        self.assertEqual(checks["C2_BED_ROI_GEOMETRY"]["status"], "PASS")
        self.assertEqual(checks["C3_THERMAL_IN_BED_LOCK"]["status"], "PASS")
        self.assertEqual(checks["C4_K6_RADAR_VITALS"]["status"], "FAIL")
        tips_txt = "\n".join(out["adjustment_tips"])
        self.assertIn("1.5m", tips_txt)
        self.assertIn("内旋", tips_txt)


class TestInstallCheckApiEndpoints(AioHTTPTestCase):
    async def get_application(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dashboard = ThermalDashboardApp(
            data_root=Path(self._tmp.name),
            default_device_id="ASH01202",
            auto_connect=False,
        )
        self.dashboard.radar = RadarVitalsPoller(
            device_id="ASH01202",
            config=RadarConfig(enabled=False),
        )
        self.dashboard.live_analytics.cfg.bed_roi = DEFAULT_SCENARIO_BED
        self.dashboard.live_analytics.cfg.bg_warmup_s = 0.0
        self.dashboard.stream.status = lambda: {
            "stream_state": "live",
            "cached_burst_only": False,
            "connected": True,
            "device_id": "ASH01202",
            "crc_errors": 0,
            "rx_fps": 5.0,
            "sensor_fps": 11.6,
            "upstream_pace": "real",
            "verified_pace": True,
            "upstream_throttled": False,
            "jitter_p90_ms": 10.0,
            "queue_lag_s": 0.2,
            "auto_catchup": True,
            "max_lag_s": 1.8,
            "catchup_count": 0,
            "probe_cooldown_s": 0.0,
            "ws_compress": False,
            "frames_received": 10,
            "live_frames_received": 10,
        }
        return self.dashboard.create_web_app()

    async def tearDownAsync(self) -> None:
        await super().tearDownAsync()
        self._tmp.cleanup()

    async def test_install_check_http_routes_and_fusion_range_link(self) -> None:
        # Initially unverified
        self.assertFalse(self.dashboard.live_analytics.fusion._radar_ever_verified_live)

        r0 = await self.client.get("/api/install_check/status")
        self.assertEqual(r0.status, 200)
        d0 = await r0.json()
        self.assertEqual(d0["install_check"]["state"], "IDLE")

        # Start 5s check
        r_start = await self.client.post("/api/install_check/start", json={"duration_s": 5.0})
        self.assertEqual(r_start.status, 200)
        d_start = await r_start.json()
        self.assertEqual(d_start["install_check"]["state"], "RUNNING")

        # Feed 15 real thermal frames (covers 4-frame cold-start warmup + 11 solo IN_BED frames)
        temp = render_synthetic_temp_frame(
            [SimPerson(cx=44.0, cy=78.0, posture="lying_h")],
            bed_roi=DEFAULT_SCENARIO_BED,
            include_ceiling_lamp=False,
        )
        base_dt = datetime.now(CN_TZ)
        for idx in range(15):
            self.dashboard.radar._latest_raw = {
                "device_id": "ASH01202",
                "hr": 66.0,
                "br": 14.0,
                "tp": 0.0,
                "isBed": True,
                "body_movement": 0,
                "created_at": (base_dt + timedelta(seconds=idx)).strftime("%Y-%m-%dT%H:%M:%S"),
            }
            self.dashboard.radar._latest_device = "ASH01202"
            raw = encode_spi_frame(temp, frame_counter=idx + 1, timestamp_ms=1000 + idx * 400)
            frame = parse_spi_frame(raw)
            radar_snap = self.dashboard.radar.latest_snapshot()
            res = self.dashboard.live_analytics.process_frame(
                frame,
                dt_override_s=0.4,
                radar=radar_snap,
            )
            self.dashboard._last_live_analytics = res
            self.dashboard._observe_install_check(
                new_frame=True,
                analytics_res=res,
                stream_status=self.dashboard.stream.status(),
            )

        # Simulate elapsed >= duration_s and clear range-verified flag to prove PASSED activates it
        self.dashboard.live_analytics.fusion._radar_ever_verified_live = False
        self.dashboard.install_check._started_mono -= 6.0

        r_st = await self.client.get("/api/status")
        self.assertEqual(r_st.status, 200)
        st_body = await r_st.json()
        self.assertEqual(st_body["install_check"]["state"], "PASSED")
        self.assertTrue(st_body["analytics"]["fusion"]["radar_range_verified"])
        self.assertTrue(self.dashboard.live_analytics.fusion._radar_ever_verified_live)

        # Start and stop test
        r_start2 = await self.client.post("/api/install_check/start", json={"duration_s": 30.0})
        self.assertEqual(r_start2.status, 200)
        r_stop = await self.client.post("/api/install_check/stop")
        self.assertEqual(r_stop.status, 200)
        d_stop = await r_stop.json()
        self.assertEqual(d_stop["install_check"]["state"], "STOPPED")
        self.assertFalse(d_stop["install_check"]["active"])


if __name__ == "__main__":
    unittest.main()
